"""Small OpenCV drawing helpers so both windows share one look."""

from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_PLAIN = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours (match the proposal figures: navy, teal, coral)
NAVY = (94, 56, 30)
TEAL = (138, 138, 15)
TEAL_LIGHT = (180, 200, 60)
CORAL = (79, 112, 232)
AMBER = (60, 170, 240)
WHITE = (255, 255, 255)
GREY = (190, 190, 190)
DARK = (25, 25, 25)
GREEN = (90, 200, 90)
RED = (70, 70, 230)


def scale_for(frame: np.ndarray) -> float:
    return frame.shape[0] / 720.0


def panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, colour=DARK, alpha: float = 0.65) -> None:
    """Semi-transparent filled rectangle."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, colour, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def text(frame: np.ndarray, s: str, org: tuple[int, int], size: float = 1.0, colour=WHITE, thickness: int = 1,
         font=FONT, shadow: bool = False) -> int:
    """Draw text; returns its width in pixels."""
    k = scale_for(frame)
    fs, th = size * k, max(1, int(round(thickness * k)))
    if shadow:   # same thickness: some OpenCV fonts get wider when bolder
        cv2.putText(frame, s, (org[0] + 2, org[1] + 2), font, fs, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(frame, s, org, font, fs, colour, th, cv2.LINE_AA)
    return cv2.getTextSize(s, font, fs, th)[0][0]


def text_size(frame: np.ndarray, s: str, size: float = 1.0, thickness: int = 1, font=FONT) -> tuple[int, int]:
    k = scale_for(frame)
    (w, h), _ = cv2.getTextSize(s, font, size * k, max(1, int(round(thickness * k))))
    return w, h


def centred_text(frame: np.ndarray, s: str, y: int, size: float = 1.0, colour=WHITE, thickness: int = 1) -> None:
    w, _ = text_size(frame, s, size, thickness)
    text(frame, s, ((frame.shape[1] - w) // 2, y), size, colour, thickness)


def bar(frame: np.ndarray, x: int, y: int, w: int, h: int, fraction: float, colour=TEAL, back=(60, 60, 60)) -> None:
    fraction = float(np.clip(fraction, 0, 1))
    cv2.rectangle(frame, (x, y), (x + w, y + h), back, -1)
    if fraction > 0:
        cv2.rectangle(frame, (x, y), (x + int(w * fraction), y + h), colour, -1)


def chip(frame: np.ndarray, s: str, x: int, y: int, colour=TEAL, size: float = 0.55) -> int:
    """Rounded-looking label; returns its width."""
    k = scale_for(frame)
    tw, th = text_size(frame, s, size)
    pad = int(10 * k)
    cv2.rectangle(frame, (x, y), (x + tw + 2 * pad, y + th + 2 * pad), colour, -1)
    text(frame, s, (x + pad, y + th + pad), size, WHITE)
    return tw + 2 * pad


def dot(frame: np.ndarray, x: int, y: int, ok: bool) -> None:
    k = scale_for(frame)
    cv2.circle(frame, (x, y), int(8 * k), GREEN if ok else RED, -1, cv2.LINE_AA)


def countdown(frame: np.ndarray, number: int, fraction: float, label: str = "", top: int = 0,
              bottom: int | None = None) -> None:
    """Big centred countdown digit inside a ring that drains as the second passes.

    fraction: share of the current second still left (1 -> 0). top/bottom: free
    vertical area to centre in (between the UI panels).
    """
    k = scale_for(frame)
    h, w = frame.shape[:2]
    bottom = h if bottom is None else bottom
    cx, cy = w // 2, (top + bottom) // 2 - int(15 * k)
    r = int(95 * k)
    ring = max(2, int(7 * k))
    x1, y1, x2, y2 = cx - r - ring, cy - r - ring, cx + r + ring, cy + r + ring
    roi = frame[y1:y2, x1:x2]
    disc = roi.copy()
    cv2.circle(disc, (r + ring, r + ring), r, DARK, -1, cv2.LINE_AA)
    cv2.addWeighted(disc, 0.7, roi, 0.3, 0, dst=roi)
    cv2.circle(frame, (cx, cy), r, (80, 80, 80), ring, cv2.LINE_AA)
    cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, 360 * float(np.clip(fraction, 0, 1)), AMBER, ring, cv2.LINE_AA)
    s = str(number)
    tw, th = text_size(frame, s, 4.0, 5)
    text(frame, s, (cx - tw // 2, cy + th // 2), 4.0, WHITE, 5)
    if label:
        lw, _ = text_size(frame, label, 0.7)
        text(frame, label, (cx - lw // 2, cy + r + int(40 * k)), 0.7, WHITE, 1, shadow=True)


def fit_to_display(frame: np.ndarray, max_w: int = 1280, max_h: int = 720) -> np.ndarray:
    """Resize so the UI looks the same on any webcam resolution."""
    h, w = frame.shape[:2]
    k = min(max_w / w, max_h / h)
    if abs(k - 1) < 0.01:
        return frame
    return cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_LINEAR)
