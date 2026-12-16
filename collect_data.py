"""Record PSL hand-landmark samples from the webcam (proposal section 7).

Only landmark numbers are saved - never video, images or faces.

Examples
    python collect_data.py --person A                          # every sign, 40 samples each
    python collect_data.py --person F1 --signs salaam haan     # just these signs
    python collect_data.py --person A --lighting dim --distance far --samples 10

Keys:  SPACE start / pause    R redo (delete) last sample    N next sign    Q quit
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2

from psl import config, ui
from psl.camera import CameraError, open_source
from psl.dataset import SessionWriter, count_table, load_dataset, validate_id
from psl.hand_tracking import HandTracker, draw_hand
from psl.live import SequenceBuffer

WINDOW = "PSL data collection"


def parse_args() -> argparse.Namespace:
    keys = [s.key for s in config.VOCABULARY]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--person", required=True, help="person ID, e.g. A, F1, F2, F3, X (no names - keeps data anonymous)")
    p.add_argument("--signs", nargs="+", choices=keys, default=keys, metavar="SIGN",
                   help=f"signs to record (default: all). Choices: {' '.join(keys)}")
    p.add_argument("--samples", type=int, default=config.DEFAULT_SAMPLES_PER_SESSION,
                   help=f"samples per sign in this session (default {config.DEFAULT_SAMPLES_PER_SESSION})")
    p.add_argument("--lighting", choices=config.LIGHTING_TAGS, default="normal", help="tag for this session's lighting")
    p.add_argument("--distance", choices=config.DISTANCE_TAGS, default="mid", help="tag for camera distance")
    p.add_argument("--camera", default="0", help="camera index (default 0) or a video file path")
    p.add_argument("--no-mirror", action="store_true", help="don't flip the image like a mirror")
    p.add_argument("--data-dir", default=str(config.DATA_DIR), help="where landmark CSVs are saved")
    p.add_argument("--autostart", action="store_true", help=argparse.SUPPRESS)   # skip the SPACE prompt (tests)
    p.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)    # no window (tests)
    return p.parse_args()


class Collector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.person = validate_id(args.person, "Person ID")
        self.signs = [config.sign_by_key(k) for k in args.signs]
        self.sign_index = 0
        self.state = "intro"            # intro -> rest -> recording -> rest ... -> next sign
        self.state_since = time.monotonic()
        self.get_ready = True           # next rest is the longer countdown (new sign or after a pause)
        self.buffer = SequenceBuffer()
        self.writer: SessionWriter | None = None
        self.message = ""
        self.message_until = 0.0
        self.session_counts: dict[str, int] = {}
        self.data_dir = Path(args.data_dir)
        existing = count_table(load_dataset(self.data_dir))
        self.existing = existing[self.person].to_dict() if self.person in existing.columns else {}
        if args.autostart:
            self.start_sign()

    # ----------------------------------------------------------------- state
    @property
    def sign(self) -> config.Sign:
        return self.signs[self.sign_index]

    @property
    def count(self) -> int:
        return len(self.writer) if self.writer else 0

    def set_state(self, state: str) -> None:
        self.state = state
        self.state_since = time.monotonic()
        self.buffer.clear()

    def flash(self, msg: str, seconds: float = 1.5) -> None:
        self.message, self.message_until = msg, time.monotonic() + seconds

    def start_sign(self) -> None:
        self.writer = SessionWriter(self.person, self.sign.key, self.args.lighting, self.args.distance, self.data_dir)
        self.get_ready = True
        self.set_state("rest")

    @property
    def rest_seconds(self) -> float:
        return config.GET_READY_SECONDS if self.get_ready else config.PAUSE_BETWEEN_SAMPLES

    @property
    def countdown(self) -> tuple[int, float] | None:
        """(digit to show, share of that second left) during the 3-2-1 after SPACE, else None."""
        if self.state != "rest" or not self.get_ready:
            return None
        left = self.rest_seconds - (time.monotonic() - self.state_since)
        if left <= 0:
            return None
        digit = math.ceil(left)
        return digit, left - (digit - 1)

    def finish_sign(self) -> bool:
        """Returns False when every sign is done."""
        if self.writer is not None:
            self.session_counts[self.sign.key] = len(self.writer)
            self.writer = None
        if self.sign_index + 1 >= len(self.signs):
            self.state = "finished"
            return False
        self.sign_index += 1
        self.set_state("intro")
        if self.args.autostart:
            self.start_sign()
        return True

    def on_key(self, key: int) -> bool:
        """Returns False to quit."""
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key == ord(" "):
            if self.state == "intro":
                self.start_sign()
            elif self.state in ("rest", "recording"):
                self.set_state("paused")
            elif self.state == "paused":
                self.get_ready = True
                self.set_state("rest")
        elif key in (ord("r"), ord("R")) and self.writer is not None:
            if self.writer.remove_last():
                self.flash("Last sample deleted - record it again")
                if self.state == "recording":
                    self.set_state("rest")
        elif key in (ord("n"), ord("N")):
            if not self.finish_sign():
                return False
        return self.state != "finished"

    def on_frame(self, hand) -> bool:
        """Advance the state machine. Returns False when finished."""
        if self.state == "finished":
            return False
        now = time.monotonic()
        if self.state == "rest":
            if now - self.state_since >= self.rest_seconds and hand is not None:
                self.get_ready = False
                self.set_state("recording")
        if self.state == "recording":
            if not self.buffer.push(hand):
                self.flash("Hand lost - sample restarted")
                self.set_state("rest")
            elif self.buffer.full:
                self.writer.add_sample(self.buffer.array(), list(self.buffer.handedness))
                if self.count >= self.args.samples:
                    self.flash(f"{self.sign.label}: {self.count} samples saved", 2.5)
                    return self.finish_sign()
                self.set_state("rest")
        return True

    # ------------------------------------------------------------------ draw
    def draw(self, frame, hand) -> None:
        k = ui.scale_for(frame)
        h, w = frame.shape[:2]
        if hand is not None:
            draw_hand(frame, hand)

        # top bar
        ui.panel(frame, 0, 0, w, int(92 * k), ui.NAVY, 0.8)
        x = int(20 * k)
        ui.text(frame, f"Person {self.person}", (x, int(36 * k)), 0.8, ui.WHITE, 1)
        ui.text(frame, f"Sign {self.sign_index + 1}/{len(self.signs)}   lighting: {self.args.lighting}   "
                       f"distance: {self.args.distance}", (x, int(70 * k)), 0.55, ui.GREY)
        ui.dot(frame, w - int(170 * k), int(30 * k), hand is not None)
        ui.text(frame, "hand" if hand is not None else "no hand", (w - int(152 * k), int(37 * k)), 0.6,
                ui.WHITE if hand is not None else ui.GREY)

        # sign name
        kind = "moving sign" if self.sign.kind == "dynamic" else "static sign"
        ui.panel(frame, 0, int(92 * k), w, int(170 * k), ui.DARK, 0.55)
        tw = ui.text(frame, self.sign.label.upper(), (x, int(150 * k)), 1.6, ui.TEAL_LIGHT, 2)
        ui.chip(frame, kind, x + tw + int(20 * k), int(112 * k), ui.CORAL if self.sign.kind == "dynamic" else ui.TEAL)

        # bottom area: progress and guide
        ui.panel(frame, 0, h - int(200 * k), w, h, ui.DARK, 0.7)
        y = h - int(165 * k)
        done = self.count
        ui.text(frame, f"Samples {done}/{self.args.samples}", (x, y), 0.7)
        already = self.existing.get(self.sign.key, 0)
        if already:
            ui.text(frame, f"(already in dataset for {self.person}: {already})", (x + int(260 * k), y), 0.5, ui.GREY)
        ui.bar(frame, x, y + int(12 * k), w - 2 * x, int(10 * k), done / max(1, self.args.samples), ui.TEAL)

        state_y = y + int(60 * k)
        if self.state == "intro":
            ui.text(frame, "Press SPACE to start recording this sign", (x, state_y), 0.8, ui.AMBER)
        elif self.state == "paused":
            ui.text(frame, "PAUSED - press SPACE to continue", (x, state_y), 0.8, ui.AMBER)
        elif self.state == "rest":
            if self.countdown is not None:
                msg = "Get into position - recording starts after the countdown"
            elif hand is None:
                msg = "Show one hand to the camera - recording starts when it is seen"
            else:
                msg = "Get ready..."
            ui.text(frame, msg, (x, state_y), 0.8, ui.WHITE)
        elif self.state == "recording":
            ui.text(frame, "RECORDING", (x, state_y), 0.8, ui.RED, 2)
            ui.bar(frame, x + int(190 * k), state_y - int(18 * k), w - 2 * x - int(190 * k), int(18 * k),
                   len(self.buffer) / self.buffer.length, ui.CORAL)
            cv2.circle(frame, (w - int(30 * k), int(130 * k)), int(12 * k), ui.RED, -1, cv2.LINE_AA)

        tip = ("Do the whole movement while the red bar fills." if self.sign.kind == "dynamic"
               else "Hold the hand shape still while the red bar fills.")
        ui.text(frame, tip + "  Change distance/angle a little between samples.", (x, state_y + int(38 * k)),
                0.5, ui.GREY)
        ui.text(frame, "SPACE start/pause   R redo last   N next sign   Q quit", (x, h - int(16 * k)), 0.5, ui.GREY)

        countdown = self.countdown
        if countdown is not None:   # big 3-2-1 in the middle of the screen
            digit, fraction = countdown
            ui.countdown(frame, digit, fraction, f"Get ready: {self.sign.label}" if hand is not None
                         else "Show one hand to the camera", top=int(170 * k), bottom=h - int(200 * k))
        elif self.message and time.monotonic() < self.message_until:
            ui.panel(frame, w // 2 - int(330 * k), h // 2 - int(40 * k), w // 2 + int(330 * k), h // 2 + int(30 * k),
                     ui.NAVY, 0.85)
            ui.centred_text(frame, self.message, h // 2 + int(8 * k), 0.75)


def main() -> int:
    args = parse_args()
    try:
        collector = Collector(args)
        cap = open_source(args.camera)
    except (ValueError, CameraError) as exc:
        print(f"Error: {exc}")
        return 1

    print(f"Recording person '{collector.person}', {len(collector.signs)} sign(s), {args.samples} samples each.")
    print(f"Only hand landmark numbers are saved to {collector.data_dir} - no video.")
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        with HandTracker(mirrored=not args.no_mirror) as tracker:
            running = True
            while running:
                ok, frame = cap.read()
                if not ok:
                    print("Camera/video stream ended.")
                    break
                if not args.no_mirror:
                    frame = cv2.flip(frame, 1)
                frame = ui.fit_to_display(frame)
                hand = tracker.process(frame)
                running = collector.on_frame(hand)
                collector.draw(frame, hand)
                if args.headless:
                    continue
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    running = collector.on_key(key) and running
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if collector.writer is not None:
            collector.session_counts[collector.sign.key] = len(collector.writer)
        cap.release()
        cv2.destroyAllWindows()

    print("\nThis session:")
    for key, n in collector.session_counts.items():
        print(f"  {key:<10} {n} samples")
    table = count_table(load_dataset(collector.data_dir))
    if not table.empty:
        print("\nWhole dataset (samples per sign and person):")
        print(table.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
