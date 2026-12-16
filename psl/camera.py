"""Opening the webcam (or a video file, handy for testing without a camera)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2


class CameraError(RuntimeError):
    pass


def open_source(source: str | int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """source: camera index (0 = default webcam) or path to a video file."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if isinstance(source, int):
        attempts = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for api in attempts:
            cap = cv2.VideoCapture(source, api)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, 30)
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        raise CameraError(f"Could not open camera {source}. Is another app using it? "
                          "Try --camera 1 for a second camera.")
    path = Path(source)
    if not path.exists():
        raise CameraError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise CameraError(f"Could not open video file {path}")
    return cap


def is_file_source(source: str | int) -> bool:
    return not (isinstance(source, int) or str(source).isdigit())
