"""Feature engineering: from MediaPipe points to numbers a model can learn from.

Proposal section 5:
    p_i' = (p_i - p_wrist) / || p_ref - p_wrist ||

* Centre on the wrist   -> where the hand sits in the frame stops mattering.
* Scale by hand size    -> near and far hands look the same.
* Mirror left hands     -> left- and right-handed signers produce the same numbers.

Random Forest input: one frame  -> 63 numbers (21 points x 3).
LSTM input:          30 frames  -> 30 x 66 numbers. The extra 3 numbers per frame
                     describe how the wrist travelled since the window started.
                     Wrist-centring alone would erase that path, and a word like
                     "Salaam" is mostly the path of the hand, not its shape.
"""

from __future__ import annotations

import numpy as np

from . import config

EPS = 1e-6


def hand_scale(points: np.ndarray) -> np.ndarray:
    """Distance wrist -> reference landmark. points: (..., 21, 3) -> (...)."""
    ref = points[..., config.REFERENCE_LANDMARK, :] - points[..., config.WRIST, :]
    return np.maximum(np.linalg.norm(ref, axis=-1), EPS)


def _left_mask(is_left, shape: tuple[int, ...]) -> np.ndarray:
    return np.broadcast_to(np.asarray(is_left, dtype=bool), shape)


def normalize_frames(points: np.ndarray, is_left=False, mirror: bool = config.MIRROR_LEFT_HAND) -> np.ndarray:
    """Wrist-centred, size-scaled landmarks.

    points:  (..., 21, 3) raw landmark coordinates (pixels)
    is_left: bool, or bool array broadcastable to points.shape[:-2]
    returns: (..., 63)
    """
    points = np.asarray(points, dtype=np.float32)
    centred = points - points[..., config.WRIST:config.WRIST + 1, :]
    normed = centred / hand_scale(points)[..., None, None]
    if mirror:
        left = _left_mask(is_left, points.shape[:-2])
        normed[..., 0] = np.where(left[..., None], -normed[..., 0], normed[..., 0])
    return normed.reshape(*points.shape[:-2], config.FRAME_FEATURES).astype(np.float32)


def sequence_features(points: np.ndarray, is_left=False, mirror: bool = config.MIRROR_LEFT_HAND) -> np.ndarray:
    """Per-frame features for the LSTM.

    points:  (..., T, 21, 3) raw landmark coordinates
    is_left: bool, or bool array of shape points.shape[:-3] (one value per sequence)
    returns: (..., T, 66) = 63 normalised landmarks + wrist dx, wrist dy, log size change
    """
    points = np.asarray(points, dtype=np.float32)
    seq_left = np.asarray(is_left, dtype=bool)
    frame_left = np.broadcast_to(seq_left[..., None], points.shape[:-2])
    frames = normalize_frames(points, frame_left, mirror)

    scale = hand_scale(points)                                   # (..., T)
    ref_scale = np.median(scale, axis=-1, keepdims=True)         # (..., 1) robust to one bad frame
    wrist = points[..., config.WRIST, :2]                        # (..., T, 2)
    travel = (wrist - wrist[..., :1, :]) / ref_scale[..., None]  # movement since the window started
    if mirror:
        travel[..., 0] = np.where(frame_left, -travel[..., 0], travel[..., 0])
    depth = np.log(scale / ref_scale)[..., None]                 # hand moving toward / away from camera
    return np.concatenate([frames, travel, depth], axis=-1).astype(np.float32)


def motion_score(seq_feats: np.ndarray) -> np.ndarray:
    """How much the hand moves or changes shape across a (..., T, 66) window.

    = average spread over time of each landmark (shape change)
    + spread of the wrist path and size (whole-hand movement).
    Using the spread over the whole window, not frame-to-frame differences,
    keeps tracking jitter on a held sign from looking like movement.
    """
    seq_feats = np.asarray(seq_feats, dtype=np.float32)
    lead = seq_feats.shape[:-2]
    t = seq_feats.shape[-2]
    lm = seq_feats[..., :config.FRAME_FEATURES].reshape(*lead, t, config.NUM_LANDMARKS, 3)
    shape_change = np.linalg.norm(lm.std(axis=-3), axis=-1).mean(axis=-1)
    travel = np.linalg.norm(seq_feats[..., config.FRAME_FEATURES:].std(axis=-2), axis=-1)
    return shape_change + travel


def calibrate_motion_threshold(motion: np.ndarray, is_dynamic: np.ndarray) -> float | None:
    """Pick the motion cut-off that best separates static from moving signs.

    Uses training data only. Returns None if one of the two groups is missing.
    """
    motion = np.asarray(motion, dtype=float)
    is_dynamic = np.asarray(is_dynamic, dtype=bool)
    if is_dynamic.all() or (~is_dynamic).all():
        return None
    candidates = np.unique(motion)
    best_t, best_score = float(np.median(motion)), -1.0
    for t in candidates:
        pred = motion >= t
        tpr = (pred & is_dynamic).sum() / is_dynamic.sum()
        tnr = (~pred & ~is_dynamic).sum() / (~is_dynamic).sum()
        score = (tpr + tnr) / 2
        if score > best_score:
            best_t, best_score = float(t), score
    return best_t


# ---------------------------------------------------------------------------
# Optional training-time augmentation (train.py --augment N)
# ---------------------------------------------------------------------------
def augment_sequences(points: np.ndarray, copies: int, rng: np.random.Generator) -> np.ndarray:
    """Make `copies` jittered versions of each raw sequence (N, T, 21, 3).

    Small in-plane rotation around the wrist, a little landmark noise and a
    gentle speed change. Only ever applied to training people.
    """
    out = []
    n, t = points.shape[:2]
    for _ in range(copies):
        aug = points.copy()
        angle = np.deg2rad(rng.uniform(-12, 12, size=n))
        cos, sin = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
        wrist = aug[:, :, config.WRIST:config.WRIST + 1, :2]
        rel = aug[..., :2] - wrist
        aug[..., 0] = wrist[..., 0] + rel[..., 0] * cos - rel[..., 1] * sin
        aug[..., 1] = wrist[..., 1] + rel[..., 0] * sin + rel[..., 1] * cos
        noise_scale = 0.015 * hand_scale(aug)[..., None, None]
        aug = aug + rng.normal(size=aug.shape).astype(np.float32) * noise_scale
        # time warp: resample each sequence at a slightly different speed
        speed = rng.uniform(0.85, 1.15, size=n)
        for i in range(n):
            src = np.clip(np.arange(t) * speed[i] + rng.uniform(0, max(0.0, t - t * speed[i])), 0, t - 1)
            lo = np.floor(src).astype(int)
            hi = np.minimum(lo + 1, t - 1)
            w = (src - lo)[:, None, None]
            aug[i] = aug[i, lo] * (1 - w) + aug[i, hi] * w
        out.append(aug.astype(np.float32))
    return np.concatenate(out, axis=0) if out else points[:0]
