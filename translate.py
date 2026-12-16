"""Live PSL translator: webcam -> hand landmarks -> sign -> on-screen text + speech.

Examples
    python translate.py                    # hybrid model (Random Forest for still hands, LSTM for movement)
    python translate.py --model lstm       # or random_forest
    python translate.py --no-speech

Keys:  M switch model    S speech on/off    C clear text    BACKSPACE delete last word    Q quit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from psl import config, ui
from psl.camera import CameraError, open_source
from psl.hand_tracking import HandTracker, draw_hand
from psl.live import LivePredictor, RateMeter, SequenceBuffer, Stabilizer
from psl.models import DISPLAY_NAMES, ModelBundle

WINDOW = "PSL translator"
SHORT_NAMES = {"random_forest": "Random Forest", "lstm": "LSTM", "hybrid": "Hybrid"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["hybrid", "lstm", "random_forest"], default="hybrid")
    p.add_argument("--camera", default="0", help="camera index (default 0) or a video file path")
    p.add_argument("--models-dir", default=str(config.MODELS_DIR))
    p.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD,
                   help=f"minimum confidence to accept a sign (default {config.CONFIDENCE_THRESHOLD})")
    p.add_argument("--stable", type=int, default=config.STABLE_PREDICTIONS,
                   help=f"predictions in a row needed to confirm a sign (default {config.STABLE_PREDICTIONS})")
    p.add_argument("--no-speech", action="store_true", help="start with speech muted")
    p.add_argument("--no-mirror", action="store_true", help="don't flip the image like a mirror")
    p.add_argument("--reports-dir", default=str(config.REPORTS_DIR), help="where live-session FPS logs go")
    p.add_argument("--max-frames", type=int, default=0, help=argparse.SUPPRESS)   # for automated tests
    p.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)      # for automated tests
    return p.parse_args()


class TranslatorApp:
    MODES = ["hybrid", "lstm", "random_forest"]

    def __init__(self, bundle: ModelBundle, args: argparse.Namespace):
        from psl.speech import Speaker

        self.bundle = bundle
        self.meta = bundle.meta
        self.args = args
        self.mode = args.model if args.model != "hybrid" or self.meta.motion_threshold is not None else "lstm"
        self.predictor = LivePredictor(bundle, self.mode)
        self.buffer = SequenceBuffer(self.meta.sequence_length)
        self.stabilizer = Stabilizer(args.threshold, args.stable)
        self.meter = RateMeter()
        self.transcript: list[str] = []
        self.last_prediction = None
        self.flash_word: str | None = None
        self.flash_until = 0.0
        self.speaker = Speaker(self.meta.speech, enabled=not args.no_speech)
        self.frames = 0
        self.hand_frames = 0

    def set_mode(self, mode: str) -> None:
        if mode == "hybrid" and self.meta.motion_threshold is None:
            mode = "lstm"
        self.mode = mode
        self.predictor = LivePredictor(self.bundle, mode)
        self.stabilizer.reset()

    def step(self, frame: np.ndarray, tracker: HandTracker) -> None:
        self.frames += 1
        t0 = time.perf_counter()
        hand = tracker.process(frame)
        t1 = time.perf_counter()
        self.meter.record("tracking", (t1 - t0) * 1000)
        if hand is not None:
            self.hand_frames += 1
        if not self.buffer.push(hand) or hand is None and len(self.buffer) == 0:
            self.predictor.reset()
            self.stabilizer.reset()
        pred = self.predictor.predict(self.buffer)
        self.meter.record("model", (time.perf_counter() - t1) * 1000)
        self.last_prediction = pred
        confirmed = self.stabilizer.update(pred.key if pred else None, pred.confidence if pred else 0.0)
        if confirmed:
            self.transcript.append(self.meta.display.get(confirmed, confirmed))
            self.transcript = self.transcript[-config.TRANSCRIPT_MAX_WORDS:]
            self.flash_word, self.flash_until = confirmed, time.monotonic() + 1.2
            self.speaker.say(confirmed)
        self.meter.tick()
        self.draw(frame, hand)

    def on_key(self, key: int) -> bool:
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (ord("m"), ord("M")):
            self.set_mode(self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)])
        elif key in (ord("s"), ord("S")):
            self.speaker.toggle()
        elif key in (ord("c"), ord("C")):
            self.transcript.clear()
        elif key == 8 and self.transcript:   # backspace
            self.transcript.pop()
        return True

    # ------------------------------------------------------------------ draw
    def draw(self, frame: np.ndarray, hand) -> None:
        k = ui.scale_for(frame)
        h, w = frame.shape[:2]
        pad = int(20 * k)
        if hand is not None:
            draw_hand(frame, hand)

        # top bar: model + speech status, performance
        ui.panel(frame, 0, 0, w, int(56 * k), ui.NAVY, 0.75)
        x = pad
        x += ui.chip(frame, f"Model: {SHORT_NAMES[self.mode]}", x, int(10 * k), ui.TEAL) + int(10 * k)
        speech = "on" if self.speaker.enabled and self.speaker.backend != "none" else "off"
        ui.chip(frame, f"Speech: {speech}", x, int(10 * k), ui.TEAL if speech == "on" else (90, 90, 90))
        perf = (f"{self.meter.fps:4.1f} FPS   tracking {self.meter.mean('tracking'):4.1f} ms   "
                f"model {self.meter.mean('model'):4.1f} ms")
        tw, _ = ui.text_size(frame, perf, 0.5)
        ui.text(frame, perf, (w - tw - pad, int(36 * k)), 0.5, ui.GREY)

        # centre message when there is no hand
        if hand is None and len(self.buffer) == 0:
            ui.panel(frame, w // 2 - int(320 * k), int(90 * k), w // 2 + int(320 * k), int(170 * k), ui.DARK, 0.7)
            ui.centred_text(frame, "No hand detected", int(125 * k), 0.85, ui.AMBER)
            ui.centred_text(frame, "Show one hand to the camera - plain background, good light", int(155 * k),
                            0.5, ui.GREY)
        elif self.mode == "lstm" and not self.buffer.full:
            ui.centred_text(frame, f"Reading movement... {len(self.buffer)}/{self.buffer.length}",
                            int(100 * k), 0.6, ui.GREY)

        # bottom panel: current sign, confidence, top-3, transcript
        top = h - int(190 * k)
        ui.panel(frame, 0, top, w, h, ui.DARK, 0.72)
        pred = self.last_prediction
        flashing = self.flash_word and time.monotonic() < self.flash_until
        if flashing:
            word, colour, conf = self.meta.display.get(self.flash_word, self.flash_word), ui.TEAL_LIGHT, 1.0
        elif pred and pred.key and pred.confidence >= self.stabilizer.threshold:
            word, colour, conf = self.meta.display.get(pred.key, pred.key), ui.WHITE, pred.confidence
        elif pred and pred.key:   # not sure yet: show the best guess, greyed out
            word, colour, conf = self.meta.display.get(pred.key, pred.key) + "?", (120, 120, 120), pred.confidence
        else:
            word, colour, conf = "", ui.GREY, 0.0
        ui.text(frame, word, (pad, top + int(72 * k)), 2.0, colour, 3)
        if pred:
            ui.text(frame, f"confidence {pred.confidence * 100:3.0f}%   via {SHORT_NAMES[pred.source]}",
                    (pad, top + int(104 * k)), 0.5, ui.GREY)
            ui.bar(frame, pad, top + int(114 * k), int(420 * k), int(8 * k), conf,
                   ui.TEAL if conf >= self.stabilizer.threshold else ui.AMBER)
            ui.bar(frame, pad, top + int(126 * k), int(420 * k), int(4 * k), self.stabilizer.progress, ui.CORAL)
            # top-3 list on the right
            tx = w - int(330 * k)
            ui.text(frame, "Top guesses", (tx, top + int(30 * k)), 0.5, ui.GREY)
            for i, (key, p) in enumerate(pred.top):
                y = top + int((58 + i * 26) * k)
                ui.text(frame, self.meta.display.get(key, key), (tx, y), 0.55, ui.WHITE)
                ui.bar(frame, tx + int(140 * k), y - int(12 * k), int(160 * k), int(10 * k), p, ui.TEAL)
        if self.transcript:
            ui.text(frame, "  ".join(self.transcript), (pad, top + int(160 * k)), 0.75, ui.WHITE)
        else:
            ui.text(frame, "Confirmed signs will appear here", (pad, top + int(160 * k)), 0.55, (130, 130, 130))
        ui.text(frame, "M model   S speech   C clear   BACKSPACE undo   Q quit", (pad, h - int(8 * k)), 0.42, ui.GREY)

    def stats(self) -> dict:
        fps = np.array(self.meter.all_fps[30:] or self.meter.all_fps or [0.0])
        return {"ended_at": datetime.now().isoformat(timespec="seconds"), "model": self.mode,
                "frames": self.frames, "frames_with_hand": self.hand_frames,
                "fps_mean": float(fps.mean()), "fps_min": float(fps.min()),
                "tracking_ms_mean": self.meter.mean("tracking"), "model_ms_mean": self.meter.mean("model"),
                "speech_backend": self.speaker.backend, "words": self.transcript}


def main() -> int:
    args = parse_args()
    print("Loading models ...")
    try:
        bundle = ModelBundle.load(args.models_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    meta = bundle.meta
    print(f"  {len(meta.labels)} signs: {', '.join(meta.display.get(k, k) for k in meta.labels)}")
    print(f"  trained on people: {', '.join(meta.train_people)} ({meta.trained_at})")
    try:
        cap = open_source(args.camera)
    except CameraError as exc:
        print(f"Error: {exc}")
        return 1

    app = TranslatorApp(bundle, args)
    print(f"  model: {DISPLAY_NAMES[app.mode]}   speech: {app.speaker.backend}")
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        with HandTracker(mirrored=not args.no_mirror) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera/video stream ended.")
                    break
                if not args.no_mirror:
                    frame = cv2.flip(frame, 1)
                frame = ui.fit_to_display(frame)
                app.step(frame, tracker)
                if args.headless:
                    if args.max_frames and app.frames >= args.max_frames:
                        break
                    continue
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not app.on_key(key):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if args.max_frames and app.frames >= args.max_frames:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        app.speaker.close()

    stats = app.stats()
    log_dir = Path(args.reports_dir) / "live_sessions"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"session_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nSession: {stats['frames']} frames, {stats['fps_mean']:.1f} FPS on average, "
          f"tracking {stats['tracking_ms_mean']:.1f} ms, model {stats['model_ms_mean']:.1f} ms per frame")
    print(f"Saved session stats (for the evaluation table) to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
