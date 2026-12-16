"""Real-time pieces shared by the collector and the translator app."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import config, features
from .hand_tracking import HandObservation
from .models import ModelBundle, lstm_predict_proba, restrict, rf_predict_proba


class SequenceBuffer:
    """Rolling window of the last N hand frames.

    Short tracking dropouts (<= max_missing frames) are bridged by repeating the
    last seen hand; longer ones clear the window so stale motion is never used.
    """

    def __init__(self, length: int = config.SEQUENCE_LENGTH, max_missing: int = config.MAX_MISSING_FRAMES):
        self.length = length
        self.max_missing = max_missing
        self.points: deque[np.ndarray] = deque(maxlen=length)
        self.handedness: deque[str] = deque(maxlen=length)
        self.missing = 0

    def clear(self) -> None:
        self.points.clear()
        self.handedness.clear()
        self.missing = 0

    def push(self, hand: HandObservation | None) -> bool:
        """Add one frame. Returns False if the window had to be reset."""
        if hand is None:
            if not self.points:
                return True
            self.missing += 1
            if self.missing > self.max_missing:
                self.clear()
                return False
            self.points.append(self.points[-1].copy())
            self.handedness.append(self.handedness[-1])
            return True
        self.missing = 0
        self.points.append(hand.points.copy())
        self.handedness.append(hand.handedness)
        return True

    def __len__(self) -> int:
        return len(self.points)

    @property
    def full(self) -> bool:
        return len(self.points) == self.length

    def array(self) -> np.ndarray:
        return np.stack(self.points)

    @property
    def is_left(self) -> bool:
        return sum(h == "Left" for h in self.handedness) > len(self.handedness) / 2


@dataclass
class Prediction:
    key: str | None           # sign key, or None if nothing to show
    confidence: float
    top: list[tuple[str, float]]
    source: str               # which model produced it: "random_forest" / "lstm"
    motion: float | None = None


class LivePredictor:
    """Turns the rolling window into a sign prediction with the chosen model."""

    RF_SMOOTHING = 5   # average Random Forest output over the last few frames to stop flicker

    def __init__(self, bundle: ModelBundle, mode: str = "hybrid"):
        self.bundle = bundle
        self.meta = bundle.meta
        self.mode = mode
        self._rf_history: deque[np.ndarray] = deque(maxlen=self.RF_SMOOTHING)

    def reset(self) -> None:
        self._rf_history.clear()

    def _rf(self, buffer: SequenceBuffer) -> np.ndarray:
        frame = features.normalize_frames(buffer.points[-1], buffer.handedness[-1] == "Left",
                                          self.meta.mirror_left_hand)
        self._rf_history.append(rf_predict_proba(self.bundle.rf, frame, self.bundle.n_labels))
        return np.mean(self._rf_history, axis=0)

    def predict(self, buffer: SequenceBuffer) -> Prediction | None:
        if len(buffer) == 0:
            self.reset()
            return None
        if self.mode == "random_forest":
            return self._make(self._rf(buffer), "random_forest")

        hybrid = self.mode == "hybrid" and self.meta.motion_threshold is not None
        dynamic = self.bundle.dynamic_classes
        split = hybrid and dynamic.any() and (~dynamic).any()
        if not buffer.full:
            if not hybrid:
                return None          # the LSTM waits until it has a full window
            rf = self._rf(buffer)    # hybrid: still hand assumed until the window fills
            return self._make(restrict(rf, ~dynamic) if split else rf, "random_forest")

        seq = features.sequence_features(buffer.array(), buffer.is_left, self.meta.mirror_left_hand)
        motion = float(features.motion_score(seq))
        if hybrid and motion < self.meta.motion_threshold:
            rf = self._rf(buffer)
            return self._make(restrict(rf, ~dynamic) if split else rf, "random_forest", motion)
        self._rf_history.clear()     # don't let frames from before the movement leak into the next still sign
        lstm = lstm_predict_proba(self.bundle.lstm, seq)
        return self._make(restrict(lstm, dynamic) if split else lstm, "lstm", motion)

    def _make(self, probs: np.ndarray, source: str, motion: float | None = None) -> Prediction:
        order = np.argsort(probs)[::-1][:3]
        top = [(self.meta.labels[i], float(probs[i])) for i in order]
        return Prediction(top[0][0], top[0][1], top, source, motion)


class Stabilizer:
    """Confirms a word only after it wins several predictions in a row with enough confidence.

    Risk table: "Speak only confirmed predictions" so speech never chases flicker.
    """

    def __init__(self, threshold: float = config.CONFIDENCE_THRESHOLD, stable: int = config.STABLE_PREDICTIONS,
                 cooldown: float = config.REPEAT_COOLDOWN_SECONDS):
        self.threshold = threshold
        self.stable = stable
        self.cooldown = cooldown
        self.candidate: str | None = None
        self.streak = 0
        self.fired = False              # this streak already produced a word
        self.last_confirmed: str | None = None
        self.last_time = -1e9

    def reset(self) -> None:
        self.candidate, self.streak, self.fired = None, 0, False

    @property
    def progress(self) -> float:
        return min(1.0, self.streak / self.stable) if self.candidate else 0.0

    def update(self, key: str | None, confidence: float, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        if key is None or confidence < self.threshold:
            self.reset()
            return None
        if key == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak, self.fired = key, 1, False
        if self.fired or self.streak < self.stable:
            return None                 # holding a sign never repeats it
        if key == self.last_confirmed and now - self.last_time < self.cooldown:
            return None                 # same word again too soon: wait for the cooldown
        self.fired = True
        self.last_confirmed, self.last_time = key, now
        return key


class RateMeter:
    """Frames per second and average stage timings over a sliding window."""

    def __init__(self, window: int = 30):
        self.times: deque[float] = deque(maxlen=window)
        self.all_fps: list[float] = []
        self.stage: dict[str, deque[float]] = {}

    def tick(self) -> float:
        self.times.append(time.perf_counter())
        fps = self.fps
        if fps:
            self.all_fps.append(fps)
        return fps

    @property
    def fps(self) -> float:
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / max(self.times[-1] - self.times[0], 1e-6)

    def record(self, name: str, ms: float) -> None:
        self.stage.setdefault(name, deque(maxlen=60)).append(ms)

    def mean(self, name: str) -> float:
        values = self.stage.get(name)
        return float(np.mean(values)) if values else 0.0
