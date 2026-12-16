"""Train both models on the same data (proposal section 6, "how the comparison stays fair")."""

from __future__ import annotations

from datetime import datetime

import numpy as np

from . import config, features
from .dataset import LandmarkDataset
from .models import ModelBundle, label_order, metadata_for, train_lstm, train_random_forest


def train_bundle(train: LandmarkDataset, test_person: str | None, epochs: int = config.LSTM_EPOCHS,
                 augment: int = 0, verbose: int = 1, seed: int = config.RANDOM_SEED) -> tuple[ModelBundle, dict]:
    """Train Random Forest + LSTM on `train` and calibrate the hybrid's motion threshold.

    Nothing from the test person is used here: not for training, not for early
    stopping and not for the motion threshold.
    """
    if test_person is not None and test_person in set(train.persons.tolist()):
        raise ValueError(f"Test person '{test_person}' is in the training data - refusing to train.")
    labels = label_order(train.signs)
    if len(labels) < 2:
        raise ValueError("Need at least two different signs to train a classifier.")

    original = train
    if augment > 0:
        rng = np.random.default_rng(seed)
        extra = features.augment_sequences(train.points, augment, rng)
        rep = lambda a: np.tile(a, augment)  # noqa: E731
        train = train.concat(LandmarkDataset(extra, rep(train.is_left), rep(train.signs), rep(train.persons),
                                             rep(train.lighting), rep(train.distance),
                                             np.array([f"{s}-aug" for s in rep(train.sample_ids)], dtype=object)))

    say = print if verbose else (lambda *a, **k: None)
    say(f"  Training Random Forest on {len(train)} samples x {train.points.shape[1]} frames ...")
    rf, rf_secs = train_random_forest(train, labels, seed=seed)
    say(f"  Random Forest done in {rf_secs:.1f} s")
    say(f"  Training LSTM on {len(train)} sequences (max {epochs} epochs, early stopping) ...")
    lstm, history, lstm_secs = train_lstm(train, labels, epochs=epochs, seed=seed, verbose=1 if verbose > 1 else 0)
    say(f"  LSTM done in {lstm_secs:.1f} s after {len(history['loss'])} epochs "
        f"(best validation accuracy {max(history.get('val_accuracy', [0])):.3f})")

    # Hybrid: motion threshold from ORIGINAL training samples (augmented copies are not real motion)
    seq = features.sequence_features(original.points, original.is_left)
    motion = features.motion_score(seq)
    kinds = np.array([config.sign_by_key(s).kind if s in {v.key for v in config.VOCABULARY} else "static"
                      for s in original.signs])
    threshold = features.calibrate_motion_threshold(motion, kinds == "dynamic")

    meta = metadata_for(labels, motion_threshold=threshold, train_people=sorted(set(original.persons.tolist())),
                        test_person=test_person, trained_at=datetime.now().isoformat(timespec="seconds"),
                        training_seconds={"random_forest": rf_secs, "lstm": lstm_secs},
                        lstm_epochs_run=len(history["loss"]), lstm_max_epochs=epochs, augment_copies=augment)
    return ModelBundle(rf, lstm, meta), history
