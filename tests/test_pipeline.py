"""End-to-end check on SYNTHETIC data: load -> person split -> train both -> evaluate -> live predictor.

Slow-ish (trains a small LSTM). Numbers here only prove the code works; they say
nothing about real PSL accuracy.
"""

import json

import numpy as np
import pytest

from psl.dataset import load_dataset, person_split
from psl.evaluation import evaluate_bundle
from psl.hand_tracking import HandObservation
from psl.live import LivePredictor, SequenceBuffer
from psl.models import ModelBundle
from psl.training import train_bundle
from tests.synthetic import make_sample, write_dataset


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    write_dataset(root / "data", per_person=10, seed=1)
    ds = load_dataset(root / "data")
    train, test = person_split(ds, "X")
    bundle, history = train_bundle(train, "X", epochs=60, verbose=0)
    bundle.save(root / "models")
    return root, ds, train, test, bundle, history


def test_dataset_loaded(trained):
    _, ds, train, test, _, _ = trained
    assert len(ds.people) == 5 and len(set(ds.signs)) == 12
    assert "X" not in set(train.persons) and set(test.persons) == {"X"}
    assert ds.is_left[ds.persons == "F2"].all()          # the left-handed synthetic signer


def test_training_respects_the_held_out_person(trained):
    _, _, train, _, bundle, _ = trained
    assert "X" not in bundle.meta.train_people
    assert bundle.meta.test_person == "X"
    assert bundle.meta.motion_threshold is not None
    with pytest.raises(ValueError):
        train_bundle(train.concat(trained[3]), "X", epochs=1, verbose=0)


def test_evaluation_writes_reports_and_beats_chance(trained):
    root, _, train, test, bundle, history = trained
    loaded = ModelBundle.load(root / "models")
    out = root / "reports"
    metrics = evaluate_bundle(loaded, test, out, "Synthetic test", history, len(train))
    for name in ("random_forest", "lstm", "hybrid"):
        assert (out / f"confusion_{name}.png").exists()
        assert (out / f"per_sign_{name}.csv").exists()
        assert metrics["models"][name]["accuracy"] > 0.5
        assert metrics["models"][name]["latency_ms"]["median_ms"] > 0
    assert (out / "results.md").read_text(encoding="utf-8").startswith("# Synthetic test")
    assert (out / "lstm_training_curve.png").exists()
    json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    m = metrics["models"]
    # moving signs that share a hand shape with a letter need the sequence model
    assert m["lstm"]["by_sign_type"]["dynamic"]["accuracy"] >= m["random_forest"]["by_sign_type"]["dynamic"]["accuracy"]


def test_live_predictor_on_a_stream(trained):
    _, _, _, _, bundle, _ = trained
    rng = np.random.default_rng(9)
    for mode in ("hybrid", "lstm", "random_forest"):
        predictor = LivePredictor(bundle, mode)
        buf = SequenceBuffer(bundle.meta.sequence_length)
        pts, hands = make_sample("shukriya", "X", "mid", "normal", rng)
        preds = []
        for p, h in zip(pts, hands):
            buf.push(HandObservation(p, h, 0.9))
            preds.append(predictor.predict(buf))
        last = preds[-1]
        assert last is not None and last.key in bundle.meta.labels
        assert 0 <= last.confidence <= 1 and len(last.top) == 3
        if mode == "lstm":
            assert preds[0] is None     # LSTM waits for a full window
