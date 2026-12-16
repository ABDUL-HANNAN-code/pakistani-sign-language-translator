"""Recorder state machine, driven by a fake clock and a fake hand (no camera needed)."""

import argparse

import numpy as np
import pytest

import collect_data
from psl import config
from psl.dataset import load_dataset
from psl.hand_tracking import HandObservation


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(collect_data.time, "monotonic", c.monotonic)
    return c


def _hand():
    pts = np.random.default_rng(0).normal(300, 40, (21, 3)).astype(np.float32)
    return HandObservation(pts, "Right", 0.9)


def _collector(tmp_path, signs=("alif", "salaam"), samples=2):
    args = argparse.Namespace(person="T", signs=list(signs), samples=samples, lighting="normal", distance="mid",
                              camera="0", no_mirror=False, data_dir=str(tmp_path), autostart=False, headless=True)
    return collect_data.Collector(args)


def _record_one(col, clock, hand):
    for _ in range(config.SEQUENCE_LENGTH):
        clock.t += 0.033
        result = col.on_frame(hand)
    return result


def test_countdown_then_short_rest_between_samples(tmp_path, clock):
    col = _collector(tmp_path)
    hand = _hand()
    assert col.state == "intro"
    col.on_key(ord(" "))                                     # start the first sign
    clock.t = config.GET_READY_SECONDS - 0.1
    col.on_frame(hand)
    assert col.state == "rest"                               # still counting down
    clock.t = config.GET_READY_SECONDS + 0.01
    col.on_frame(hand)
    assert col.state == "recording"
    _record_one(col, clock, hand)
    assert col.count == 1 and col.state == "rest"
    start = clock.t
    clock.t = start + config.PAUSE_BETWEEN_SAMPLES + 0.01   # later samples only wait the short pause
    col.on_frame(hand)
    assert col.state == "recording"


def test_countdown_shows_3_2_1_then_records(tmp_path, clock):
    col = _collector(tmp_path)
    hand = _hand()
    assert config.GET_READY_SECONDS == 3.0
    col.on_key(ord(" "))
    digits = []
    for t in (0.0, 0.5, 1.2, 1.9, 2.4, 2.95):
        clock.t = t
        col.on_frame(hand)
        digits.append(col.countdown[0])
    assert digits == [3, 3, 2, 2, 1, 1]
    clock.t = 3.01
    col.on_frame(hand)
    assert col.countdown is None and col.state == "recording"
    _record_one(col, clock, hand)
    assert col.countdown is None          # no 3-2-1 between later samples, only after SPACE
    col.on_key(ord(" "))                  # pause ...
    clock.t += 5
    col.on_key(ord(" "))                  # ... and resume: the countdown comes back
    assert col.countdown[0] == 3


def test_moves_to_next_sign_and_finishes_cleanly(tmp_path, clock):
    col = _collector(tmp_path, samples=1)
    hand = _hand()
    col.on_key(ord(" "))
    clock.t += config.GET_READY_SECONDS + 0.01
    col.on_frame(hand)
    assert _record_one(col, clock, hand) is True             # alif done -> next sign
    assert col.sign.key == "salaam" and col.state == "intro"
    col.on_key(ord(" "))
    clock.t += config.GET_READY_SECONDS + 0.01
    col.on_frame(hand)
    assert _record_one(col, clock, hand) is False            # last sign done -> stop
    assert col.state == "finished"
    assert col.on_frame(hand) is False                       # extra frames after finishing are harmless
    ds = load_dataset(tmp_path)
    assert sorted(ds.signs.tolist()) == ["alif", "salaam"]
    assert set(ds.is_left.tolist()) == {False}


def test_pause_restores_countdown_and_redo_deletes(tmp_path, clock):
    col = _collector(tmp_path, samples=3)
    hand = _hand()
    col.on_key(ord(" "))
    clock.t += config.GET_READY_SECONDS + 0.01
    col.on_frame(hand)
    _record_one(col, clock, hand)
    assert col.count == 1
    col.on_key(ord("r"))                                     # redo: delete the last sample
    assert col.count == 0
    col.on_key(ord(" "))                                     # pause
    assert col.state == "paused"
    col.on_key(ord(" "))                                     # resume -> full countdown again
    clock.t += config.PAUSE_BETWEEN_SAMPLES + 0.1
    col.on_frame(hand)
    assert col.state == "rest" and col.get_ready
    assert col.on_key(ord("q")) is False
