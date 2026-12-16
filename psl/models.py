"""The two classifiers from proposal section 6, plus saving/loading.

* Random Forest  - one frame (63 numbers) -> sign. Fast baseline for static signs.
* LSTM network   - 30 frames (30 x 66)   -> sign. Sees motion, for moving signs.
* Hybrid         - a motion score decides per window: still hand -> Random Forest,
                   moving hand -> LSTM. The cut-off is learned from training people only.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np

from . import config, features
from .dataset import LandmarkDataset

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # keep TensorFlow start-up quiet

RF_FILE = "random_forest.joblib"
LSTM_FILE = "lstm.keras"
META_FILE = "metadata.json"
MODEL_NAMES = ("random_forest", "lstm", "hybrid")
DISPLAY_NAMES = {"random_forest": "Random Forest", "lstm": "LSTM", "hybrid": "Hybrid (RF + LSTM)"}


@dataclass
class ModelMetadata:
    labels: list[str]                     # class index -> sign key
    kinds: dict[str, str]                 # sign key -> "static" / "dynamic"
    display: dict[str, str]               # sign key -> on-screen text
    speech: dict[str, str]                # sign key -> spoken text
    sequence_length: int
    mirror_left_hand: bool
    motion_threshold: float | None
    train_people: list[str]
    test_person: str | None
    trained_at: str
    training_seconds: dict[str, float] = field(default_factory=dict)
    lstm_epochs_run: int = 0
    lstm_max_epochs: int = 0
    augment_copies: int = 0

    def save(self, folder: Path) -> None:
        (Path(folder) / META_FILE).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "ModelMetadata":
        return cls(**json.loads((Path(folder) / META_FILE).read_text(encoding="utf-8")))


def label_order(signs: np.ndarray) -> list[str]:
    """Labels in vocabulary order (unknown keys appended alphabetically)."""
    present = set(signs.tolist())
    order = [s.key for s in config.VOCABULARY if s.key in present]
    return order + sorted(present - set(order))


def encode(signs: np.ndarray, labels: list[str]) -> np.ndarray:
    index = {k: i for i, k in enumerate(labels)}
    return np.array([index[s] for s in signs], dtype=np.int64)


def metadata_for(labels: list[str], **kwargs) -> ModelMetadata:
    def lookup(key: str):
        try:
            return config.sign_by_key(key)
        except KeyError:
            return config.Sign(key, key.title(), "static", key)
    signs = {k: lookup(k) for k in labels}
    return ModelMetadata(
        labels=labels,
        kinds={k: s.kind for k, s in signs.items()},
        display={k: s.label for k, s in signs.items()},
        speech={k: s.speech_text for k, s in signs.items()},
        sequence_length=config.SEQUENCE_LENGTH,
        mirror_left_hand=config.MIRROR_LEFT_HAND,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------
def rf_training_matrix(ds: LandmarkDataset, mirror: bool) -> np.ndarray:
    """Every frame of every training sample becomes one Random Forest row."""
    frames = features.normalize_frames(ds.points, ds.is_left[:, None], mirror)   # (N, T, 63)
    return frames.reshape(-1, config.FRAME_FEATURES)


def train_random_forest(ds: LandmarkDataset, labels: list[str], mirror: bool = config.MIRROR_LEFT_HAND,
                        seed: int = config.RANDOM_SEED):
    from sklearn.ensemble import RandomForestClassifier

    x = rf_training_matrix(ds, mirror)
    y = np.repeat(encode(ds.signs, labels), ds.points.shape[1])
    model = RandomForestClassifier(n_estimators=config.RF_TREES, n_jobs=-1, random_state=seed,
                                   class_weight="balanced", min_samples_leaf=2)
    start = time.perf_counter()
    model.fit(x, y)
    seconds = time.perf_counter() - start
    model.set_params(n_jobs=1)   # single-sample prediction is faster without a thread pool
    return model, seconds


def rf_predict_proba(model, frame_feats: np.ndarray, n_labels: int) -> np.ndarray:
    """(..., 63) -> (..., n_labels). Handles classes missing from training."""
    flat = frame_feats.reshape(-1, config.FRAME_FEATURES)
    probs = model.predict_proba(flat)
    if probs.shape[1] != n_labels:
        full = np.zeros((len(flat), n_labels), dtype=np.float32)
        full[:, model.classes_] = probs
        probs = full
    return probs.reshape(*frame_feats.shape[:-1], n_labels).astype(np.float32)


# ---------------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------------
def set_seeds(seed: int = config.RANDOM_SEED) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    import keras

    keras.utils.set_random_seed(seed)


def build_lstm(n_classes: int, seq_len: int = config.SEQUENCE_LENGTH, n_features: int = config.SEQUENCE_FEATURES):
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(seq_len, n_features)),
        layers.LSTM(config.LSTM_UNITS, return_sequences=True),
        layers.Dropout(config.LSTM_DROPOUT),
        layers.LSTM(config.LSTM_UNITS),
        layers.Dropout(config.LSTM_DROPOUT),
        layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ], name="psl_lstm")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def train_lstm(ds: LandmarkDataset, labels: list[str], mirror: bool = config.MIRROR_LEFT_HAND,
               epochs: int = config.LSTM_EPOCHS, seed: int = config.RANDOM_SEED, verbose: int = 1):
    """Validation data for early stopping comes from the training people only."""
    import keras
    from sklearn.model_selection import train_test_split

    set_seeds(seed)
    x = features.sequence_features(ds.points, ds.is_left, mirror)
    y = encode(ds.signs, labels)
    idx = np.arange(len(y))
    try:
        tr, va = train_test_split(idx, test_size=config.LSTM_VALIDATION_SHARE, random_state=seed, stratify=y)
    except ValueError:   # a class with a single sample cannot be stratified
        tr, va = train_test_split(idx, test_size=config.LSTM_VALIDATION_SHARE, random_state=seed)

    model = build_lstm(len(labels), x.shape[1], x.shape[2])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.LSTM_PATIENCE, min_delta=1e-3,
                                         restore_best_weights=True)
    start = time.perf_counter()
    history = model.fit(x[tr], y[tr], validation_data=(x[va], y[va]), epochs=epochs,
                        batch_size=config.LSTM_BATCH_SIZE, callbacks=[stop], verbose=verbose, shuffle=True)
    seconds = time.perf_counter() - start
    return model, history.history, seconds


def _compiled(model):
    """Graph-compiled forward pass. Eager Keras runs the LSTM time loop op by op
    (~150 ms per call on a laptop CPU); the compiled version takes ~3 ms."""
    fn = getattr(model, "_psl_predict_fn", None)
    if fn is None:
        import tensorflow as tf

        shape = [None, *model.input_shape[1:]]
        fn = tf.function(lambda x: model(x, training=False),
                         input_signature=[tf.TensorSpec(shape, tf.float32)], reduce_retracing=True)
        model._psl_predict_fn = fn
    return fn


def lstm_predict_proba(model, seq_feats: np.ndarray, batch_size: int = 256) -> np.ndarray:
    seq_feats = np.asarray(seq_feats, dtype=np.float32)
    fn = _compiled(model)
    if seq_feats.ndim == 2:
        return fn(seq_feats[None]).numpy()[0]
    out = [fn(seq_feats[i:i + batch_size]).numpy() for i in range(0, len(seq_feats), batch_size)]
    return np.concatenate(out) if out else np.zeros((0, model.output_shape[-1]), np.float32)


# ---------------------------------------------------------------------------
# Hybrid
# ---------------------------------------------------------------------------
def restrict(probs: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Zero out classes that are not allowed and renormalise (unchanged if nothing is left)."""
    p = probs * allowed
    total = p.sum(axis=-1, keepdims=True)
    return np.where(total > 0, p / np.maximum(total, 1e-12), probs).astype(np.float32)


def hybrid_proba(rf_probs: np.ndarray, lstm_probs: np.ndarray, motion: np.ndarray,
                 threshold: float | None, dynamic_classes: np.ndarray | None = None) -> np.ndarray:
    """Still hand -> Random Forest, choosing among static signs.
    Moving hand -> LSTM, choosing among moving signs."""
    if threshold is None:
        return lstm_probs
    if dynamic_classes is not None and dynamic_classes.any() and (~dynamic_classes).any():
        rf_probs = restrict(rf_probs, ~dynamic_classes)
        lstm_probs = restrict(lstm_probs, dynamic_classes)
    use_lstm = np.asarray(motion) >= threshold
    return np.where(np.asarray(use_lstm)[..., None], lstm_probs, rf_probs)


# ---------------------------------------------------------------------------
# Bundle: everything the live app and the evaluator need
# ---------------------------------------------------------------------------
@dataclass
class ModelBundle:
    rf: object
    lstm: object
    meta: ModelMetadata

    def save(self, folder: Path = config.MODELS_DIR) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.rf, folder / RF_FILE, compress=3)
        self.lstm.save(folder / LSTM_FILE)
        self.meta.save(folder)

    @classmethod
    def load(cls, folder: Path = config.MODELS_DIR) -> "ModelBundle":
        import keras

        folder = Path(folder)
        missing = [f for f in (RF_FILE, LSTM_FILE, META_FILE) if not (folder / f).exists()]
        if missing:
            raise FileNotFoundError(f"No trained models in {folder} (missing {', '.join(missing)}). "
                                    "Record data with collect_data.py, then run train.py.")
        rf = joblib.load(folder / RF_FILE)
        rf.set_params(n_jobs=1)
        lstm = keras.models.load_model(folder / LSTM_FILE)
        return cls(rf, lstm, ModelMetadata.load(folder))

    @property
    def n_labels(self) -> int:
        return len(self.meta.labels)

    @property
    def dynamic_classes(self) -> np.ndarray:
        return np.array([self.meta.kinds.get(k) == "dynamic" for k in self.meta.labels])

    def predict_dataset(self, ds: LandmarkDataset, rf_frame: int = config.RF_EVAL_FRAME) -> dict[str, np.ndarray]:
        """Class probabilities from all three models for every sample in ds."""
        mirror = self.meta.mirror_left_hand
        seq = features.sequence_features(ds.points, ds.is_left, mirror)
        frame = features.normalize_frames(ds.points[:, rf_frame], ds.is_left, mirror)
        rf = rf_predict_proba(self.rf, frame, self.n_labels)
        lstm = lstm_predict_proba(self.lstm, seq)
        motion = features.motion_score(seq)
        hybrid = hybrid_proba(rf, lstm, motion, self.meta.motion_threshold, self.dynamic_classes)
        return {"random_forest": rf, "lstm": lstm, "hybrid": hybrid, "motion": motion}
