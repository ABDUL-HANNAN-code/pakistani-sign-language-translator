import numpy as np
import pandas as pd
import pytest

from psl import config
from psl.dataset import SessionWriter, count_table, load_dataset, person_split, validate_id
from psl.hand_tracking import HandObservation
from psl.live import SequenceBuffer, Stabilizer
from tests.synthetic import make_sample


def test_session_writer_round_trip_and_redo(tmp_path):
    rng = np.random.default_rng(0)
    w = SessionWriter("A", "salaam", "dim", "far", tmp_path)
    pts1, hand1 = make_sample("salaam", "A", "far", "dim", rng)
    pts2, hand2 = make_sample("salaam", "A", "far", "dim", rng)
    w.add_sample(pts1, hand1)
    w.add_sample(pts2, hand2)
    assert w.remove_last()
    assert len(w) == 1
    ds = load_dataset(tmp_path)
    assert len(ds) == 1
    assert ds.points.shape == (1, config.SEQUENCE_LENGTH, 21, 3)
    np.testing.assert_allclose(ds.points[0], pts1, atol=1e-3)
    assert ds.signs[0] == "salaam" and ds.persons[0] == "A"
    assert ds.lighting[0] == "dim" and ds.distance[0] == "far"
    # files contain only numbers and labels - no image data
    df = pd.read_csv(w.path)
    assert list(df.columns[:7]) == ["sample_id", "person", "sign", "lighting", "distance", "handedness", "frame"]
    assert len(df.columns) == 7 + 63


def test_removing_every_sample_deletes_the_file(tmp_path):
    rng = np.random.default_rng(1)
    w = SessionWriter("A", "haan", "normal", "mid", tmp_path)
    w.add_sample(*make_sample("haan", "A", "mid", "normal", rng))
    assert w.path.exists()
    w.remove_last()
    assert not w.path.exists()


def test_incomplete_samples_are_skipped(tmp_path):
    rng = np.random.default_rng(2)
    w = SessionWriter("A", "bay", "normal", "mid", tmp_path)
    w.add_sample(*make_sample("bay", "A", "mid", "normal", rng))
    pts, hand = make_sample("bay", "A", "mid", "normal", rng, t=config.SEQUENCE_LENGTH - 5)
    w.add_sample(pts, hand)
    ds = load_dataset(tmp_path)
    assert len(ds) == 1 and len(ds.skipped) == 1


def test_person_split_keeps_test_person_out(tmp_path):
    rng = np.random.default_rng(3)
    for person in ("A", "F1", "X"):
        w = SessionWriter(person, "alif", "normal", "mid", tmp_path)
        for _ in range(2):
            w.add_sample(*make_sample("alif", person, "mid", "normal", rng))
    ds = load_dataset(tmp_path)
    train, test = person_split(ds, "X")
    assert set(train.persons) == {"A", "F1"} and set(test.persons) == {"X"}
    with pytest.raises(ValueError):
        person_split(ds, "nobody")
    table = count_table(ds)
    assert table.loc["alif", "TOTAL"] == 6


def test_ids_are_validated():
    assert validate_id("F1", "Person")
    with pytest.raises(ValueError):
        validate_id("../etc", "Person")


def _obs(x=0.0):
    pts = np.zeros((21, 3), np.float32)
    pts[:, 0] = x
    pts[9] = [x, -1.0, 0]
    return HandObservation(pts, "Right", 0.9)


def test_sequence_buffer_bridges_short_gaps_and_resets_on_long_ones():
    buf = SequenceBuffer(length=5, max_missing=2)
    assert buf.push(None) and len(buf) == 0          # nothing yet, nothing to fill
    for i in range(3):
        buf.push(_obs(i))
    assert buf.push(None) and buf.push(None)          # two missing frames are bridged
    assert buf.full
    assert not buf.push(None)                          # third missing frame -> reset
    assert len(buf) == 0


def test_stabilizer_confirms_once_and_respects_cooldown():
    st = Stabilizer(threshold=0.7, stable=3, cooldown=2.0)
    results = [st.update("haan", 0.9, now=t * 0.1) for t in range(6)]
    assert results == [None, None, "haan", None, None, None]   # holding the sign doesn't repeat it
    assert st.update("haan", 0.4, now=0.7) is None               # low confidence resets the streak
    assert [st.update("haan", 0.9, now=0.8 + t * 0.1) for t in range(3)] == [None] * 3  # within cooldown
    # still signing it once the cooldown is over -> confirmed exactly once
    assert [st.update("haan", 0.9, now=5 + t * 0.1) for t in range(3)] == ["haan", None, None]
    assert [st.update("nahi", 0.95, now=5.5 + t * 0.1) for t in range(3)][-1] == "nahi"
