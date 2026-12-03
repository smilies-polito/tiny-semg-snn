"""The split and the configuration (CPU, no data)."""
from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf.errors import ConfigKeyError

from bioadapt import protocol
from bioadapt.config import load, run_dir
from bioadapt.model import ring_differences


def meta(subject: int, sessions: range, reps: range) -> pd.DataFrame:
    return pd.DataFrame([(subject, s, r) for s in sessions for r in reps], columns=["subject", "session", "repetition"])


def test_db6_split():
    params = load("db6", []).dataset.protocol
    split = protocol.build_split(params, meta(2, range(1, 11), range(1, 13)), 2, [])
    assert {s for _, s, _ in split.train} == {1, 2, 3, 4, 5}
    assert {r for _, _, r in split.validation} == {11, 12}
    assert [t.session for t in split.target_sessions] == [6, 7, 8, 9, 10]  # subject 2's session 4 is no target
    assert [t.role for t in split.target_sessions] == ["tune", "report", "report", "report", "report"]
    assert split.target_sessions[1].calibration(3) == [(2, 7, 1), (2, 7, 2), (2, 7, 3)]


def test_grabmyo_tuning_subject_only_tunes():
    params = load("grabmyo", []).dataset.protocol
    assert {t.role for t in protocol.build_split(params, meta(8, range(1, 4), range(1, 8)), 8, [8]).target_sessions} \
        == {"tune"}
    assert {t.role for t in protocol.build_split(params, meta(9, range(1, 4), range(1, 8)), 9, [8]).target_sessions} \
        == {"report"}


def test_calibration_never_overlaps_the_scored_reps():
    params = load("grabmyo", ["dataset.protocol.ks=[1,2,3,4]"]).dataset.protocol
    with pytest.raises(ValueError, match="overlap"):
        protocol.build_split(params, meta(9, range(1, 4), range(1, 8)), 9, [])


def test_presets_and_unknown_keys():
    assert load("db6", ["net=bands1"]).network.bands_hz == [120]
    assert load("grabmyo", ["net=no-dendrites"]).network.dendrites is False
    assert load("db6", []).network.taus_ms == [10, 400]
    with pytest.raises(ConfigKeyError):
        load("db6", ["network.no_such_key=1"])


def test_a_run_lives_in_its_own_folder():
    assert run_dir(load("db6", ["subject=3", "seed=1"])) == Path("runs/db6/ours/seed1/subject3")
    with pytest.raises(ValueError):
        run_dir(load("db6", []))  # no subject


def test_dendrites_are_neighbour_differences():
    m = ring_differences([[0, 1, 2], [3, 4]], 5)
    assert torch.allclose(m.sum(1), torch.zeros(5))  # every row is a difference
    assert torch.allclose(m[2], torch.tensor([-1.0, 0, 1, 0, 0]) / 2 ** 0.5)  # the ring closes: e2 - e0
