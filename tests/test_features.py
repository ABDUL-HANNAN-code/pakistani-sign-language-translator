import numpy as np

from psl import config, features
from tests.synthetic import make_sample


def _hand(rng):
    pts, _ = make_sample("ray", "A", "mid", "normal", rng)
    return pts


def test_frame_features_ignore_position_and_size():
    rng = np.random.default_rng(1)
    seq = _hand(rng)
    frame = seq[0]
    moved = frame.copy()
    moved[:, :2] += np.array([123.0, -45.0])
    bigger = frame * 1.7
    base = features.normalize_frames(frame)
    assert base.shape == (config.FRAME_FEATURES,)
    np.testing.assert_allclose(features.normalize_frames(moved), base, atol=1e-4)
    np.testing.assert_allclose(features.normalize_frames(bigger), base, atol=1e-4)
    # wrist sits at the origin and the reference landmark is at distance 1
    pts = base.reshape(21, 3)
    np.testing.assert_allclose(pts[config.WRIST], 0, atol=1e-6)
    assert abs(np.linalg.norm(pts[config.REFERENCE_LANDMARK]) - 1) < 1e-5


def test_left_hand_is_mirrored_to_match_right_hand():
    rng = np.random.default_rng(2)
    frame = _hand(rng)[0]
    mirrored = frame.copy()
    mirrored[:, 0] = 1000 - mirrored[:, 0]
    right = features.normalize_frames(frame, is_left=False)
    left = features.normalize_frames(mirrored, is_left=True)
    np.testing.assert_allclose(left, right, atol=1e-4)
    assert not np.allclose(features.normalize_frames(mirrored, is_left=False), right, atol=1e-2)


def test_sequence_features_shape_and_translation_invariance():
    rng = np.random.default_rng(3)
    seq = _hand(rng)
    f = features.sequence_features(seq)
    assert f.shape == (config.SEQUENCE_LENGTH, config.SEQUENCE_FEATURES)
    shifted = seq.copy()
    shifted[..., :2] += 77.0
    np.testing.assert_allclose(features.sequence_features(shifted), f, atol=1e-4)
    batch = features.sequence_features(np.stack([seq, shifted]), np.array([False, False]))
    assert batch.shape == (2, config.SEQUENCE_LENGTH, config.SEQUENCE_FEATURES)


def test_trajectory_features_capture_hand_movement():
    """Wrist-centring alone hides the path of the hand; the extra features must keep it."""
    rng = np.random.default_rng(4)
    still = _hand(rng)[0]
    seq_still = np.repeat(still[None], config.SEQUENCE_LENGTH, axis=0)
    seq_move = seq_still.copy()
    seq_move[..., 0] += np.linspace(0, 200, config.SEQUENCE_LENGTH)[:, None]
    a = features.sequence_features(seq_still)
    b = features.sequence_features(seq_move)
    np.testing.assert_allclose(a[:, :config.FRAME_FEATURES], b[:, :config.FRAME_FEATURES], atol=1e-4)
    assert b[-1, config.FRAME_FEATURES] > 1.0          # wrist travelled to the right
    assert features.motion_score(b) > features.motion_score(a)


def test_motion_threshold_separates_static_and_moving():
    rng = np.random.default_rng(5)
    static = [make_sample(s, "A", "mid", "normal", rng)[0] for s in ("alif", "bay", "jeem") for _ in range(5)]
    moving = [make_sample(s, "A", "mid", "normal", rng)[0] for s in ("salaam", "haan", "nahi") for _ in range(5)]
    seqs = features.sequence_features(np.array(static + moving))
    motion = features.motion_score(seqs)
    is_dyn = np.array([False] * len(static) + [True] * len(moving))
    thr = features.calibrate_motion_threshold(motion, is_dyn)
    assert thr is not None
    assert ((motion >= thr) == is_dyn).mean() >= 0.9
    assert features.calibrate_motion_threshold(motion, np.zeros_like(is_dyn)) is None


def test_augmentation_keeps_shape_and_changes_values():
    rng = np.random.default_rng(6)
    seqs = np.stack([_hand(rng) for _ in range(4)])
    aug = features.augment_sequences(seqs, 2, rng)
    assert aug.shape == (8, *seqs.shape[1:])
    assert np.isfinite(aug).all()
    assert not np.allclose(aug[:4], seqs)
