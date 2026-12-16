"""Synthetic hand-landmark data for TESTING THE PIPELINE ONLY.

These are made-up hands, not PSL. They exist so the code can be checked end to
end before real recordings exist. Never report results from this data.

Design: each static "letter" is a different finger pattern. Two moving "words"
reuse a static letter's hand shape and differ only by movement, so a
one-frame model must confuse them while a sequence model can separate them.
One person is left-handed, to exercise mirroring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from psl import config
from psl.dataset import SessionWriter

# Extended hand in hand units (wrist -> middle MCP ~ 1), image coords (y grows downward)
_EXTENDED = np.array([
    [0.00, 0.00, 0.0],
    [-0.35, -0.25, -0.05], [-0.60, -0.45, -0.08], [-0.78, -0.65, -0.10], [-0.92, -0.82, -0.12],
    [-0.30, -0.95, -0.02], [-0.33, -1.35, -0.04], [-0.35, -1.60, -0.05], [-0.36, -1.82, -0.06],
    [0.00, -1.00, -0.02], [0.00, -1.45, -0.04], [0.00, -1.72, -0.05], [0.00, -1.95, -0.06],
    [0.25, -0.93, -0.02], [0.28, -1.33, -0.04], [0.30, -1.58, -0.05], [0.31, -1.78, -0.06],
    [0.47, -0.82, -0.02], [0.53, -1.12, -0.04], [0.56, -1.30, -0.05], [0.58, -1.46, -0.06],
], dtype=np.float32)
_FINGERS = [(1, [2, 3, 4]), (5, [6, 7, 8]), (9, [10, 11, 12]), (13, [14, 15, 16]), (17, [18, 19, 20])]

SHAPES = {   # thumb, index, middle, ring, pinky (1 = extended)
    "alif": (1, 0, 0, 0, 0), "bay": (0, 1, 0, 0, 0), "jeem": (0, 1, 1, 0, 0), "daal": (0, 1, 1, 1, 0),
    "ray": (0, 1, 1, 1, 1), "seen": (1, 1, 0, 0, 1), "kaaf": (1, 1, 1, 0, 0), "meem": (0, 0, 0, 0, 1),
    "salaam": (0, 1, 1, 1, 1),     # same shape as "ray"  - only the movement differs
    "shukriya": (1, 1, 1, 1, 1),
    "haan": (0, 0, 0, 0, 0),
    "nahi": (0, 1, 0, 0, 0),       # same shape as "bay"  - only the movement differs
}
PEOPLE = {   # size, finger-length factor, base tilt (deg), speed, left-handed
    "A": (1.00, 1.00, 0, 1.0, False), "F1": (0.90, 1.06, 6, 1.15, False), "F2": (1.10, 0.95, -5, 0.9, True),
    "F3": (0.95, 1.03, 9, 1.05, False), "X": (1.05, 0.97, -8, 0.95, False),
}


def hand_shape(pattern, finger_len: float, rng) -> np.ndarray:
    pts = _EXTENDED.copy()
    for (mcp, joints), ext in zip(_FINGERS, pattern):
        base = pts[mcp]
        for j, curl in zip(joints, (0.55, 0.30, 0.12)):
            vec = (_EXTENDED[j] - base) * finger_len
            pts[j] = base + (vec if ext else vec * curl + np.array([0.05, 0.12, -0.35]) * (1 - curl))
    return pts + rng.normal(0, 0.015, pts.shape).astype(np.float32)


def trajectory(sign: str, t: int, speed: float, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame offset (T,2) in hand units, rotation (T,) in degrees, scale (T,)."""
    s = np.linspace(0, 1, t) * speed
    phase = rng.uniform(0, 0.3)
    off, rot, scl = np.zeros((t, 2)), np.zeros(t), np.ones(t)
    if sign == "salaam":
        off[:, 0], off[:, 1], scl = 1.2 * s, -0.8 * s, 1 + 0.35 * s
    elif sign == "shukriya":
        off[:, 1], scl = 1.0 * s, 1 + 0.25 * s
    elif sign == "haan":
        off[:, 1] = 0.45 * np.sin(2 * np.pi * (2 * s + phase))
    elif sign == "nahi":
        rot = 25 * np.sin(2 * np.pi * (2 * s + phase))
        off[:, 0] = 0.3 * np.sin(2 * np.pi * (2 * s + phase))
    return off, rot, scl


def make_sample(sign: str, person: str, distance: str, lighting: str, rng, t: int = config.SEQUENCE_LENGTH):
    size, finger_len, tilt, speed, left = PEOPLE[person]
    shape = hand_shape(SHAPES[sign], finger_len, rng)
    dynamic = config.sign_by_key(sign).kind == "dynamic"
    off, rot, scl = trajectory(sign, t, speed * rng.uniform(0.85, 1.15), rng) if dynamic else \
        (np.cumsum(rng.normal(0, 0.01, (t, 2)), axis=0), np.zeros(t), np.ones(t))
    px = 110 * size * {"near": 1.5, "mid": 1.0, "far": 0.65}[distance] * rng.uniform(0.9, 1.1)
    noise = 0.02 * (2.0 if lighting == "dim" else 1.0)
    centre = np.array([rng.uniform(500, 780), rng.uniform(420, 520)])
    base_tilt = tilt + rng.uniform(-8, 8)
    frames = []
    for i in range(t):
        a = np.deg2rad(base_tilt + rot[i])
        r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = shape.copy()
        p[:, :2] = p[:, :2] @ r.T
        p = p * scl[i] + rng.normal(0, noise, p.shape)
        p[:, :2] += off[i]
        if left:
            p[:, 0] *= -1
        p[:, :2] = p[:, :2] * px + centre
        p[:, 2] *= px
        frames.append(p)
    return np.array(frames, dtype=np.float32), ["Left" if left else "Right"] * t


def write_dataset(data_dir: Path, per_person: int = 12, people=None, signs=None, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    people = people or list(PEOPLE)
    signs = signs or list(SHAPES)
    conditions = [("normal", "mid", 0.6), ("dim", "mid", 0.2), ("normal", "far", 0.2)]
    for person in people:
        for sign in signs:
            for lighting, distance, share in conditions:
                n = max(1, round(per_person * share))
                w = SessionWriter(person, sign, lighting, distance, data_dir)
                w._stamp += f"{lighting}{distance}"   # unique sample ids per condition in the same second
                for _ in range(n):
                    w.add_sample(*make_sample(sign, person, distance, lighting, rng))
