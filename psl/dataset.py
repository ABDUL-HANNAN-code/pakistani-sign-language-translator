"""Saving and loading the self-recorded PSL landmark dataset.

Storage format (proposal section 7, "privacy by design"):
only hand landmark numbers are written, never video or images.

    data/landmarks/<person>/<sign>/<date-time>_<lighting>_<distance>.csv

One CSV row = one video frame of one sample:
    sample_id, person, sign, lighting, distance, handedness, frame, x0, y0, z0, ... x20, y20, z20

x and y are pixel positions in the (mirrored) webcam image; z is MediaPipe's
relative depth in the same units as x. Normalisation happens later, in
features.py, so the raw numbers stay reusable for other experiments.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

LANDMARK_COLUMNS = [f"{axis}{i}" for i in range(config.NUM_LANDMARKS) for axis in "xyz"]
META_COLUMNS = ["sample_id", "person", "sign", "lighting", "distance", "handedness", "frame"]
ALL_COLUMNS = META_COLUMNS + LANDMARK_COLUMNS

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def validate_id(value: str, what: str) -> str:
    if not _ID_PATTERN.match(value):
        raise ValueError(f"{what} '{value}' must be 1-32 letters, digits, '-' or '_'")
    return value


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
class SessionWriter:
    """Collects samples for one (person, sign, lighting, distance) session.

    The CSV is rewritten after every change, so a crash or Ctrl+C never loses
    more than the sample being recorded.
    """

    def __init__(self, person: str, sign: str, lighting: str, distance: str, data_dir: Path = config.DATA_DIR):
        self.person = validate_id(person, "Person ID")
        self.sign = validate_id(sign, "Sign key")
        self.lighting = lighting
        self.distance = distance
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = Path(data_dir) / person / sign / f"{stamp}_{lighting}_{distance}.csv"
        self._stamp = stamp
        self._samples: list[pd.DataFrame] = []
        self._counter = 0

    def __len__(self) -> int:
        return len(self._samples)

    def add_sample(self, points: np.ndarray, handedness: list[str]) -> str:
        """points: (T, 21, 3); handedness: one 'Left'/'Right' per frame."""
        points = np.asarray(points, dtype=np.float32)
        t = points.shape[0]
        self._counter += 1
        sample_id = f"{self.person}-{self.sign}-{self._stamp}-{self._counter:03d}"
        df = pd.DataFrame(points.reshape(t, -1), columns=LANDMARK_COLUMNS)
        df.insert(0, "frame", np.arange(t))
        df.insert(0, "handedness", handedness)
        df.insert(0, "distance", self.distance)
        df.insert(0, "lighting", self.lighting)
        df.insert(0, "sign", self.sign)
        df.insert(0, "person", self.person)
        df.insert(0, "sample_id", sample_id)
        self._samples.append(df)
        self._flush()
        return sample_id

    def remove_last(self) -> bool:
        if not self._samples:
            return False
        self._samples.pop()
        self._flush()
        return True

    def _flush(self) -> None:
        if not self._samples:
            if self.path.exists():
                self.path.unlink()
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        pd.concat(self._samples, ignore_index=True).to_csv(tmp, index=False, float_format="%.4f")
        tmp.replace(self.path)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@dataclass
class LandmarkDataset:
    points: np.ndarray        # (N, T, 21, 3) float32 raw landmarks
    is_left: np.ndarray       # (N,) True if the sample was signed with the left hand
    signs: np.ndarray         # (N,) sign keys
    persons: np.ndarray       # (N,) person IDs
    lighting: np.ndarray      # (N,)
    distance: np.ndarray      # (N,)
    sample_ids: np.ndarray    # (N,)
    skipped: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.signs)

    def subset(self, mask: np.ndarray) -> "LandmarkDataset":
        mask = np.asarray(mask)
        return LandmarkDataset(self.points[mask], self.is_left[mask], self.signs[mask], self.persons[mask],
                               self.lighting[mask], self.distance[mask], self.sample_ids[mask])

    @property
    def people(self) -> list[str]:
        return sorted(set(self.persons.tolist()))

    def concat(self, other: "LandmarkDataset") -> "LandmarkDataset":
        return LandmarkDataset(*(np.concatenate([a, b]) for a, b in [
            (self.points, other.points), (self.is_left, other.is_left), (self.signs, other.signs),
            (self.persons, other.persons), (self.lighting, other.lighting), (self.distance, other.distance),
            (self.sample_ids, other.sample_ids)]))


def _empty(seq_len: int) -> LandmarkDataset:
    e = np.array([], dtype=object)
    return LandmarkDataset(np.zeros((0, seq_len, config.NUM_LANDMARKS, 3), np.float32),
                           np.zeros(0, bool), e, e, e, e, e)


def load_dataset(data_dir: Path = config.DATA_DIR, seq_len: int = config.SEQUENCE_LENGTH,
                 signs: list[str] | None = None) -> LandmarkDataset:
    """Read every CSV under data_dir into arrays. Incomplete samples are skipped."""
    files = sorted(Path(data_dir).rglob("*.csv"))
    if not files:
        return _empty(seq_len)
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, dtype={"sample_id": str, "person": str, "sign": str,
                                       "lighting": str, "distance": str, "handedness": str})
        except Exception as exc:  # a half-written or hand-edited file should not stop training
            warnings.warn(f"Could not read {f}: {exc}")
            continue
        missing = set(ALL_COLUMNS) - set(df.columns)
        if missing:
            warnings.warn(f"Skipping {f}: missing columns {sorted(missing)[:5]}")
            continue
        frames.append(df[ALL_COLUMNS])
    if not frames:
        return _empty(seq_len)
    df = pd.concat(frames, ignore_index=True)
    if signs is not None:
        df = df[df["sign"].isin(signs)]
    df = df.sort_values(["sample_id", "frame"], kind="stable")

    counts = df.groupby("sample_id", sort=False)["frame"].transform("size")
    skipped = sorted(df.loc[counts != seq_len, "sample_id"].unique().tolist())
    df = df[counts == seq_len]
    n = len(df) // seq_len
    if n == 0:
        out = _empty(seq_len)
        out.skipped = skipped
        return out

    points = df[LANDMARK_COLUMNS].to_numpy(np.float32).reshape(n, seq_len, config.NUM_LANDMARKS, 3)
    first = df.iloc[::seq_len]
    left_share = (df["handedness"].to_numpy() == "Left").reshape(n, seq_len).mean(axis=1)
    return LandmarkDataset(
        points=points,
        is_left=left_share > 0.5,
        signs=first["sign"].to_numpy(dtype=object),
        persons=first["person"].to_numpy(dtype=object),
        lighting=first["lighting"].fillna("normal").to_numpy(dtype=object),
        distance=first["distance"].fillna("mid").to_numpy(dtype=object),
        sample_ids=first["sample_id"].to_numpy(dtype=object),
        skipped=skipped,
    )


def person_split(ds: LandmarkDataset, test_person: str) -> tuple[LandmarkDataset, LandmarkDataset]:
    """Proposal section 7: train on everyone except `test_person`, test on them alone."""
    if test_person not in ds.people:
        raise ValueError(f"Test person '{test_person}' has no recorded samples. "
                         f"People in the dataset: {', '.join(ds.people) or 'none'}")
    is_test = ds.persons == test_person
    train, test = ds.subset(~is_test), ds.subset(is_test)
    if len(train) == 0:
        raise ValueError("No training data left after removing the test person. Record at least two people.")
    return train, test


def count_table(ds: LandmarkDataset) -> pd.DataFrame:
    """Samples per sign (rows) and person (columns), with totals."""
    if len(ds) == 0:
        return pd.DataFrame()
    table = pd.crosstab(pd.Series(ds.signs, name="sign"), pd.Series(ds.persons, name="person"))
    order = [s.key for s in config.VOCABULARY if s.key in table.index]
    order += [s for s in table.index if s not in order]
    table = table.loc[order]
    table["TOTAL"] = table.sum(axis=1)
    return table
