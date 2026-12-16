"""MediaPipe Hands wrapper (proposal section 5, "Hand tracking").

Single-hand mode: the most confident hand in the frame is tracked
(risk table: "Hand tracking fails ... -> single-hand mode").

Works with both MediaPipe APIs:
* the classic `mediapipe.solutions.hands` API (MediaPipe <= 0.10.21), which ships its model, and
* the newer Tasks API (`HandLandmarker`), which needs `hand_landmarker.task`. That file is
  downloaded once from Google's official MediaPipe model bucket into cache/ and reused offline.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config

TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
TASK_MODEL_PATH = config.CACHE_DIR / "hand_landmarker.task"

# Landmark index pairs that form the hand skeleton, grouped by finger (Figure 2 colours)
FINGERS = {
    "palm":   [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)],
    "thumb":  [(1, 2), (2, 3), (3, 4)],
    "index":  [(5, 6), (6, 7), (7, 8)],
    "middle": [(9, 10), (10, 11), (11, 12)],
    "ring":   [(13, 14), (14, 15), (15, 16)],
    "pinky":  [(17, 18), (18, 19), (19, 20)],
}
FINGER_OF_POINT = {0: "palm", 1: "thumb", 2: "thumb", 3: "thumb", 4: "thumb",
                   5: "index", 6: "index", 7: "index", 8: "index",
                   9: "middle", 10: "middle", 11: "middle", 12: "middle",
                   13: "ring", 14: "ring", 15: "ring", 16: "ring",
                   17: "pinky", 18: "pinky", 19: "pinky", 20: "pinky"}
FINGER_COLOURS = {  # BGR
    "palm": (200, 200, 200), "thumb": (79, 112, 232), "index": (138, 138, 15),
    "middle": (157, 120, 67), "ring": (100, 165, 240), "pinky": (180, 105, 165),
}


@dataclass
class HandObservation:
    points: np.ndarray      # (21, 3): x, y in pixels; z relative depth in the same units as x
    handedness: str         # "Left" or "Right": the signer's real hand
    score: float

    @property
    def is_left(self) -> bool:
        return self.handedness == "Left"


@contextlib.contextmanager
def quiet_native_logs():
    """Hide MediaPipe's C++ start-up chatter on stderr. Set PSL_VERBOSE=1 to see it."""
    if os.environ.get("PSL_VERBOSE"):
        yield
        return
    try:
        sys.stderr.flush()
        saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 2)
    except OSError:
        yield
        return
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


def _has_solutions_api() -> bool:
    try:
        import mediapipe as mp

        return hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
    except Exception:
        return False


def ensure_task_model(path: Path = TASK_MODEL_PATH) -> Path:
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe hand model (~8 MB, one time) to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(TASK_MODEL_URL, tmp)
    tmp.replace(path)
    return path


class HandTracker:
    """Call process(frame_bgr) once per video frame; returns a HandObservation or None.

    `mirrored` says whether frames are flipped like a mirror (the apps do this by
    default). The two MediaPipe APIs label handedness differently: the classic API
    assumes a mirrored selfie image, the Tasks API reads the image as the camera
    sees it. Both are converted here so `handedness` is always the signer's real
    hand, whichever MediaPipe version recorded the data.
    """

    def __init__(self, min_detection: float = config.MIN_DETECTION_CONFIDENCE,
                 min_tracking: float = config.MIN_TRACKING_CONFIDENCE, backend: str = "auto",
                 mirrored: bool = True):
        with quiet_native_logs():   # importing MediaPipe >= 1.0 also loads TensorFlow, which is chatty
            has_solutions = _has_solutions_api()
        if backend == "auto":
            backend = "solutions" if has_solutions else "tasks"
        model_path = ensure_task_model() if backend == "tasks" else None   # outside: its progress message stays visible
        with quiet_native_logs():
            self._setup(min_detection, min_tracking, backend, model_path)
        self._frames_seen = 0
        api_assumes_mirror = self.backend == "solutions"
        self._swap_handedness = mirrored != api_assumes_mirror

    def _setup(self, min_detection: float, min_tracking: float, backend: str, model_path: Path | None) -> None:
        import mediapipe as mp

        self._mp = mp
        self.backend = backend
        if backend == "solutions":
            self._hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=1,
                                                   min_detection_confidence=min_detection,
                                                   min_tracking_confidence=min_tracking)
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path or ensure_task_model())),
                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=min_detection, min_hand_presence_confidence=min_detection,
                min_tracking_confidence=min_tracking)
            self._hands = vision.HandLandmarker.create_from_options(options)
            self._t0 = time.monotonic()
            self._last_ts = -1

    def process(self, frame_bgr: np.ndarray) -> HandObservation | None:
        self._frames_seen += 1
        if self._frames_seen <= 2:          # the first calls print one-off native warnings
            with quiet_native_logs():
                return self._process(frame_bgr)
        return self._process(frame_bgr)

    def _process(self, frame_bgr: np.ndarray) -> HandObservation | None:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.backend == "solutions":
            rgb.flags.writeable = False
            res = self._hands.process(rgb)
            if not res.multi_hand_landmarks:
                return None
            lms = res.multi_hand_landmarks[0].landmark
            cls = res.multi_handedness[0].classification[0]
            label, score = cls.label, float(cls.score)
        else:
            ts = int((time.monotonic() - self._t0) * 1000)
            ts = max(ts, self._last_ts + 1)   # timestamps must strictly increase
            self._last_ts = ts
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._hands.detect_for_video(image, ts)
            if not res.hand_landmarks:
                return None
            lms = res.hand_landmarks[0]
            cat = res.handedness[0][0]
            label, score = cat.category_name, float(cat.score)
        if self._swap_handedness:
            label = {"Left": "Right", "Right": "Left"}.get(label, label)
        points = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)
        return HandObservation(points, label, score)

    def close(self) -> None:
        try:
            with quiet_native_logs():
                self._hands.close()
        except Exception:
            pass

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def draw_hand(frame: np.ndarray, hand: HandObservation, thickness: int = 2) -> None:
    pts = hand.points[:, :2].astype(int)
    for finger, pairs in FINGERS.items():
        for a, b in pairs:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), FINGER_COLOURS[finger], thickness, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        cv2.circle(frame, (int(x), int(y)), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(x), int(y)), 4, FINGER_COLOURS[FINGER_OF_POINT[i]], 1, cv2.LINE_AA)
