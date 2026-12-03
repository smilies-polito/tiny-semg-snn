"""The one-read fit equals the ridge fits it stands for, solved on the stored points (CPU, synthetic, seconds)."""
import numpy as np
import pandas as pd
import pytest
import torch

from bioadapt.evaluate import Session, per_sample
from bioadapt.model import Net
from bioadapt.recalibrate import Skip, fit, leaked, read, ridge_solve, run_calibration, shared_readout, skip_levels

BURN = 20
N_CLASSES = 3


def tiny_session(per_row: bool) -> Session:
    """Two channels, three classes, two repetitions of each class (100 ms rows), random signal."""
    rng = np.random.default_rng(0)
    rows, start = [], 0
    for rep in (1, 2):
        for label in (0, 1, 2, 0):
            rows.append((label, rep, start, start + 100))
            start += 100
    labels = pd.DataFrame(rows, columns=["label", "repetition", "start", "end"])
    x = rng.standard_normal((start, 2)).astype(np.float32) * np.repeat(1 + labels.label.to_numpy(), 100)[:, None]
    y, row_start = per_sample(labels, start)
    return Session(x.astype(np.float32), y, row_start, labels, 1, 6)


def tiny_net() -> Net:
    torch.manual_seed(0)
    net = Net(2, N_CLASSES, [[0, 1]], dendrites=False, broadband=True, bands_hz=[50.0], band_tau_ms=5.0,
              taus_ms=[3.0, 15.0], hidden=8, mem_decay=0.9, readout_decay=0.95, delta_rel=0.2)
    with torch.no_grad():
        net.fc.weight.mul_(20)  # some spikes
        net.bias.uniform_(0.0, 0.2)
        net.gain.uniform_(0.5, 1.5)
    net.set_delta(torch.full((net.gain.numel(),), 0.01))
    net.eval().requires_grad_(False)  # frozen, as run.load_run leaves it
    return net


def points(net, readout, session, skip):
    """x, u, y at every labelled decision point of the calibration (one stream: the whole session), the plain way."""
    x_in = torch.from_numpy(session.x)[None]
    with torch.no_grad():
        spikes = net.spikes(net.heard(x_in))[0]
        levels = skip_levels(net, net.encode(x_in), skip)[0][0]
    t = np.arange(len(session.x))
    at = (t >= BURN) & ((t - BURN) % 10 == 9) & (session.y >= 0)
    u = levels[torch.from_numpy(at)]
    return torch.from_numpy(leaked(readout, spikes)[at]).double(), u.double(), torch.from_numpy(session.y[at])


@pytest.mark.parametrize("skip", [Skip(True, 0.1, "slow"), Skip(True, 0.1, "all"), Skip(False, 0.25, "slow")])
def test_one_read_equals_the_ridge_fits(skip):
    net, session = tiny_net(), tiny_session(per_row=False)
    readout = shared_readout(net)
    declared = torch.tensor([200.0, 100.0, 100.0])
    triples = [(1, 6, 1), (1, 6, 2)]
    cal = run_calibration(net, readout, session, triples, False, BURN, [skip])
    got = fit(read(cal, [1, 2], skip, None, declared), readout, 0.1, 0.03)

    x, u, y = points(net, readout, session, skip)
    w = (1 / declared.double())[y][:, None]
    onehot = torch.nn.functional.one_hot(y, N_CLASSES).double()
    W = ridge_solve((x * w).T @ x, (x * w).T @ onehot, 0.1)  # [H + 1, C]
    assert torch.allclose(got.readout.fc.weight, W[:-1].T.float(), atol=1e-5)
    keep = torch.nonzero(u.amax(0) > u.amin(0))[:, 0]
    z = (u[:, keep] - u[:, keep].mean(0)) / u[:, keep].std(0)
    z = torch.cat([z, torch.ones_like(z[:, :1])], 1)
    V = ridge_solve((z * w).T @ z, (z * w).T @ (onehot - x @ W), 0.03).T
    assert torch.equal(got.kept, keep)
    assert torch.allclose(got.V, V.float(), atol=1e-4)


def test_the_analogue_path_fits_the_floored_log_levels():
    """Analogue with log: V is the ridge fit on log max(level, floor) of the eligible stages (a NaN floor leaves a
    stage out), every eligible stage kept, and no events are counted."""
    net, session = tiny_net(), tiny_session(per_row=False)
    readout = shared_readout(net)
    skip = Skip(True, 0.1, "all", analogue=True)
    declared = torch.tensor([200.0, 100.0, 100.0])
    cal = run_calibration(net, readout, session, [(1, 6, 1), (1, 6, 2)], False, BURN, [skip])
    assert cal.events_per_ms[skip] is None
    x, levels, y = points(net, readout, session, skip)
    floor = (0.5 * levels.mean(0)).float()
    floor[0] = torch.nan
    got = fit(read(cal, [1, 2], skip, floor, declared), readout, 0.1, 0.03)

    eligible = torch.arange(1, levels.shape[1])
    u = torch.log(torch.maximum(levels[:, eligible], floor[eligible].double()))
    w = (1 / declared.double())[y][:, None]
    onehot = torch.nn.functional.one_hot(y, N_CLASSES).double()
    W = ridge_solve((x * w).T @ x, (x * w).T @ onehot, 0.1)
    z = torch.cat([(u - u.mean(0)) / u.std(0), torch.ones_like(u[:, :1])], 1)
    V = ridge_solve((z * w).T @ z, (z * w).T @ (onehot - x @ W), 0.03).T
    assert torch.equal(got.kept, eligible)
    assert torch.allclose(got.V, V.float(), atol=1e-4)
    with torch.no_grad():
        held = skip_levels(net, net.encode(torch.from_numpy(session.x)[None]), skip)[0][0]
    t = np.arange(len(session.x))
    at = torch.from_numpy((t >= BURN) & ((t - BURN) % 10 == 9) & (session.y >= 0))
    assert torch.allclose(got.skip_features(held)[at, :-1].double(), (u - u.mean(0)) / u.std(0), atol=1e-4)


def test_ratio_events_hold_the_log_level():
    """The held sum of the ratio events is the log level, log max(s, delta / g), to within one step, in whole steps."""
    net, session = tiny_net(), tiny_session(per_row=False)
    with torch.no_grad():
        m = net.encode(torch.from_numpy(session.x)[None])
        held, events = skip_levels(net, m, Skip(True, 0.2, "all"))
    gain = net.gain.flatten()
    level = torch.log(torch.maximum((m - net.bias.flatten()) / gain, net.delta_step / gain))
    assert float((held - level).abs().max()) < 0.2 + 1e-5
    steps = held / 0.2
    assert torch.allclose(steps, steps.round(), atol=1e-4)
    moved = torch.diff(steps.round(), dim=1, prepend=torch.zeros_like(steps[:, :1])).abs().sum(-1)
    assert torch.equal(moved, events)


def test_the_slow_skip_path_reads_the_last_cascade_stage_only():
    """stages="slow" holds exactly the slow (second of K = 2) stage of every input, each with its own events."""
    net, session = tiny_net(), tiny_session(per_row=False)
    with torch.no_grad():
        m = net.encode(torch.from_numpy(session.x)[None])
        every, _ = skip_levels(net, m, Skip(True, 0.2, "all"))
        slow, events = skip_levels(net, m, Skip(True, 0.2, "slow"))
    assert torch.equal(slow, every[..., 1::2])
    steps = (slow / 0.2).round()
    assert torch.equal(torch.diff(steps, dim=1, prepend=torch.zeros_like(steps[:, :1])).abs().sum(-1), events)
    with pytest.raises(ValueError):
        Skip(True, 0.2, "fast")


def test_the_first_k_reps_are_a_read_of_k_reps():
    """The read of k = 1 taken from the k = 2 calibration equals a calibration of k = 1 alone (the net is causal)."""
    net, session = tiny_net(), tiny_session(per_row=False)
    readout = shared_readout(net)
    skip = Skip(True, 0.1, "slow")
    declared = torch.ones(N_CLASSES)
    longer = read(run_calibration(net, readout, session, [(1, 6, 1), (1, 6, 2)], False, BURN, [skip]), [1], skip,
                  None, declared)
    alone = read(run_calibration(net, readout, session, [(1, 6, 1)], False, BURN, [skip]), [1], skip, None,
                 declared)
    assert longer.n == alone.n
    assert torch.equal(longer.gram, alone.gram)


def test_per_row_streams_add_up():
    """GrabMyo-like rows (each its own stream): every row's decision points are read."""
    net, session = tiny_net(), tiny_session(per_row=True)
    readout = shared_readout(net)
    skip = Skip(True, 0.1, "slow")
    cal = run_calibration(net, readout, session, [(1, 6, 1), (1, 6, 2)], True, BURN, [skip])
    rows = session.labels
    assert len(cal.y) == sum(len(range(BURN + 9, e - s, 10)) for s, e in zip(rows.start, rows.end))
