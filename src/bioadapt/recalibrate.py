"""Recalibration on a new session: the encoder and the spiking layer stay frozen; only the readout
changes, from sums that one read of the calibration accumulates.

    scores  o[p] = W x[p] + V z[p]
    x       every hidden neuron's spikes leaked with ONE time constant (the median of the trained readout's), and a
            constant leaked the same way: what the readout membrane integrates, [H + 1]
    z       the skip path: each slow encoder stage's events, a second send-on-delta stream of its log level
            log max(level, the network's event step) with step skip.step, held with no leak (so the held sum is the
            log level to within one step), standardised over the calibration, and 1
    W       ridge of the one-hot label on x
    V       ridge of what W x leaves unexplained, on z

The read (``Read``) is, over the labelled decision points p of the calibration, the class-weighted sums of a a^T and
of a y^T with a = [x; log level; 1], and the sum, sum of squares, min and max of every log level. The class weights
(``declared_counts``) are fixed before the read, from the source sessions. ``fit`` solves W, and V from the cross
sums, with no second read. Parts: none (the trained readout), refit (W alone), both (W and V).

The code runs the calibration of k_max repetitions through the network once (``run_calibration``) and takes the
read of every k from its first k repetitions: the network is causal, so these are exactly what a read of k
repetitions sees. ``Skip`` also gives the ablations: events on the level itself (no log), every stage, and the
analogue levels (no events; with the log, each stage's level is floored at a fraction of its mean on the source
sessions, ``source_floors``, and stages whose mean there is not positive are left out).
"""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import lfilter

from .evaluate import EVERY_MS, STREAMS_PER_BATCH, decisions, streams_of
from .model import send_on_delta


@dataclass(frozen=True)
class Skip:
    log: bool  # events on the log level (the paper) or on the level itself
    step: float  # the send-on-delta step: in log units with log, else x the network's own step
    stages: str  # the encoder stages it reads: slow (the last cascade stage of every input, the paper) or all
    analogue: bool = False  # the stage levels themselves at every step, no events (step unused)

    def __post_init__(self):
        if self.stages not in ("all", "slow"):
            raise ValueError(f"stages={self.stages!r}: all or slow")

    @property
    def floored(self) -> bool:
        """The log is taken at the readout, with a floor fixed from the source sessions (``source_floors``)."""
        return self.analogue and self.log


@dataclass
class Read:
    """The sums of one read (module docstring). gram, rhs: float64 [D + M + 1, D + M + 1] and [D + M + 1, C] over
    a = [x (D = H + 1); u (M eligible stages); 1]; sum_u, sum_uu, u_min, u_max [M]; n points; eligible: the stages
    in u (int64 [M]); floor: their log floor [M] (None unless the skip path is floored)."""
    gram: torch.Tensor
    rhs: torch.Tensor
    sum_u: torch.Tensor
    sum_uu: torch.Tensor
    u_min: torch.Tensor
    u_max: torch.Tensor
    n: int
    d: int  # width of x
    eligible: torch.Tensor
    floor: torch.Tensor | None
    events: bool  # u comes from events: a stage that sent none over the calibration is left out of V

    def state(self) -> int:
        """Values the read holds: the symmetric Gram, the right-hand sides and four values per stage."""
        size, n_classes = len(self.gram), self.rhs.shape[1]
        return size * (size + 1) // 2 + n_classes * size + 4 * len(self.sum_u)


@dataclass
class Fit:
    """A recalibrated readout: ``readout`` (a copy with one shared time constant and W) and the skip path (V [C, M' + 1]
    on the kept stages ``kept``, standardised by ``mean`` / ``std``; None = no skip path)."""
    readout: torch.nn.Module
    V: torch.Tensor | None = None
    kept: torch.Tensor | None = None
    floor: torch.Tensor | None = None
    mean: torch.Tensor | None = None
    std: torch.Tensor | None = None

    def skip_features(self, levels: torch.Tensor) -> torch.Tensor:
        """z [..., M' + 1] of the skip-path levels [..., N]."""
        u = levels[..., self.kept]
        if self.floor is not None:
            u = torch.log(torch.maximum(u, self.floor))
        z = (u - self.mean) / self.std
        return torch.cat([z, z.new_ones(*z.shape[:-1], 1)], -1)


def shared_readout(net) -> torch.nn.Module:
    """A copy of the net's readout whose classes all leak with the median of the trained time constants."""
    readout = copy.deepcopy(net.readout)
    tau_ms = float(np.median(readout.log_tau.detach().exp().cpu().numpy()))
    readout.log_tau.data.fill_(math.log(tau_ms))
    return readout


def skip_levels(net, m: torch.Tensor, skip: Skip) -> tuple[torch.Tensor, torch.Tensor | None]:
    """What the skip path's receiver holds for every encoder stage, from the encoder's output m [batch, time, N]
    (the stage level s = (m - offset) / gain): with skip.log, the sum of the events of step skip.step sent on
    log max(s, delta / gain); without, s rebuilt from the events of step skip.step x the network's; with
    skip.analogue, s itself (logged later, at the read). With skip.stages "slow", only the last cascade stage of every
    input, N / K of them. Returns (held [batch, time, N], the events sent at each step [batch, time], None for the
    analogue path)."""
    sel = stage_indices(net, skip.stages)
    m, offset, gain, delta = m[..., sel], net.bias.flatten()[sel], net.gain.flatten()[sel], net.delta_step[sel]
    if skip.analogue:
        return (m - offset) / gain, None
    if skip.log:
        level = torch.log(torch.maximum((m - offset) / gain, delta / gain))
        return send_on_delta(level, torch.full_like(delta, skip.step))
    held, events = send_on_delta(m, delta * skip.step)
    return (held - offset) / gain, events


def stage_indices(net, stages: str) -> torch.Tensor:
    """The encoder stages (input-major, K cascade stages per input) a skip path reads: every one, or the last
    (slowest) stage of every input."""
    n, k = net.gain.numel(), net.gain.shape[1]
    return torch.arange(n) if stages == "all" else torch.arange(k - 1, n, k)


def decision_points(n: int, burn: int, y: np.ndarray) -> np.ndarray:
    """bool [n]: the labelled decision points of a stream fed from its first sample (every EVERY_MS after burn)."""
    t = np.arange(n)
    return (t >= burn) & ((t - burn) % EVERY_MS == EVERY_MS - 1) & (y >= 0)


def repetitions(session, st) -> np.ndarray:
    """The repetition of every sample of the stream ``st`` of ``session`` (0 outside every row)."""
    rep_of_row = dict(zip(session.labels.start, session.labels.repetition))
    return np.array([rep_of_row.get(r, 0) for r in session.row_start[st.feed:st.end]])


@dataclass
class Calibration:
    """A target session's first k_max repetitions run once through the frozen network: at every labelled decision
    point (in stream order) x [P, H + 1], the label y [P], the repetition rep [P], and the levels of every Skip
    [P, N]; with the skip paths' events per ms over the whole calibration (None for the analogue path)."""
    x: torch.Tensor
    y: torch.Tensor
    rep: np.ndarray
    levels: dict
    events_per_ms: dict


def run_calibration(net, readout, session, triples, per_row: bool, burn: int, skips) -> Calibration:
    """The calibration rows ``triples`` of ``session``, each stream fed from its first sample. readout: the shared-tau
    readout whose leak x follows."""
    used, streams = streams_of({(session.subject, session.session): session}, triples, per_row, 0)
    xs, ys, reps, levels, events, steps = [], [], [], {s: [] for s in skips}, dict.fromkeys(skips, 0.0), 0
    with torch.no_grad():
        for st in streams:
            x_in = torch.from_numpy(used[0].x[st.feed:st.end])[None]  # [1, T, C]
            y = used[0].y[st.feed:st.end]
            at = decision_points(st.end - st.feed, burn, y)
            m = net.encode(x_in)
            spikes = net.spikes(net.received(m))[0]  # [T, H]
            xs.append(torch.from_numpy(leaked(readout, spikes)[at]).double())
            ys.append(torch.from_numpy(y[at]))
            reps.append(repetitions(used[0], st)[at])
            for skip in skips:
                h, sent = skip_levels(net, m, skip)
                levels[skip].append(h[0, torch.from_numpy(at)])
                if sent is not None:
                    events[skip] += float(sent.sum())
            steps += st.end - st.feed
    return Calibration(torch.cat(xs), torch.cat(ys), np.concatenate(reps),
                       {s: torch.cat(v) for s, v in levels.items()},
                       {s: None if s.analogue else events[s] / steps for s in skips})


def leaked(readout, spikes: torch.Tensor) -> np.ndarray:
    """x at every step [T, H + 1]: [spikes, 1] leaked as the shared-tau readout's membrane leaks its input current
    (decay d, scale (1 - d) / (1 - d0)), so the membrane = W x."""
    decay = torch.exp(-1.0 / readout.log_tau.exp()).cpu().numpy()  # [class], all equal; float32 as the membrane's
    scale = (1 - decay) / (1 - readout.decay)
    s = np.hstack([spikes.cpu().numpy(), np.ones((len(spikes), 1))]).astype(np.float64)
    return (scale[0] * lfilter([1], [1, -decay[0]], s, axis=0)).astype(np.float32)


def read(cal: Calibration, k_reps, skip: Skip, floor: torch.Tensor | None, declared: torch.Tensor) -> Read:
    """The read of the calibration repetitions ``k_reps`` with the skip path ``skip``. floor [N]: the log floor of every
    stage, NaN = left out (None unless ``skip.floored``); declared [C]: the declared samples per class (the class
    weights are 1 / declared)."""
    keep = torch.from_numpy(np.isin(cal.rep, list(k_reps)))
    x, y, levels = cal.x[keep], cal.y[keep], cal.levels[skip][keep]
    eligible = torch.arange(levels.shape[1]) if floor is None else torch.nonzero(~torch.isnan(floor))[:, 0]
    levels = levels[:, eligible]
    floor_e = None if floor is None else floor[eligible]
    u = (levels if floor_e is None else torch.log(torch.maximum(levels, floor_e))).double()
    a = torch.cat([x, u, torch.ones_like(x[:, :1])], 1)
    w = (1 / declared.double())[y][:, None]
    onehot = torch.nn.functional.one_hot(y, len(declared)).double()
    return Read((a * w).T @ a, (a * w).T @ onehot, u.sum(0), (u * u).sum(0), u.amin(0), u.amax(0), len(u),
                x.shape[1], eligible, floor_e, not skip.analogue)


def fit(r: Read, readout, ridge: float, skip_ridge: float | None) -> Fit:
    """Solve the parts from the read's sums: W with ridge ``ridge``, V with ``skip_ridge`` on what W x leaves (None =
    no skip path). With an event skip path, stages that sent no event over the calibration are left out of V."""
    d = r.d
    coef = ridge_solve(r.gram[:d, :d], r.rhs[:d], ridge)  # [D, C]
    refitted = copy.deepcopy(readout)
    refitted.fc.weight.data.copy_(coef[:-1].T)
    refitted.fc.bias.data.copy_(coef[-1])
    if skip_ridge is None:
        return Fit(refitted)
    keep = torch.nonzero(r.u_max > r.u_min)[:, 0] if r.events else torch.arange(len(r.eligible))
    mean = r.sum_u[keep] / r.n
    std = ((r.sum_uu[keep] - r.n * mean * mean) / (r.n - 1)).sqrt()
    rows = torch.cat([d + keep, torch.tensor([len(r.gram) - 1])])  # [u kept; 1]
    T = torch.zeros(len(rows), len(rows), dtype=torch.float64)  # [u; 1] -> [(u - mean) / std; 1]
    T[:-1, :-1] = torch.diag(1 / std)
    T[:-1, -1] = -mean / std
    T[-1, -1] = 1
    gram_z = T @ r.gram[rows][:, rows] @ T.T
    rhs_z = T @ (r.rhs[rows] - r.gram[rows][:, :d] @ coef)  # the residual's right-hand side, from the cross sums
    V = ridge_solve(gram_z, rhs_z, skip_ridge).T.float()  # [C, M' + 1]
    floor = None if r.floor is None else r.floor[keep]
    return Fit(refitted, V, r.eligible[keep], floor, mean.float(), std.float())


def ridge_solve(gram: torch.Tensor, rhs: torch.Tensor, strength: float) -> torch.Tensor:
    """(G + lambda I) w = b for every column of ``rhs``, lambda = ``strength`` x the mean diagonal of G (float64)."""
    lam = strength * gram.trace() / len(gram)
    return torch.linalg.solve(gram + lam * torch.eye(len(gram), dtype=torch.float64), rhs)


@dataclass
class Evaluation:
    """A target session's Evaluation Set run once through the frozen network: per stream the spikes and the skip-path
    levels of every Skip asked for, to score any number of recalibrated readouts."""
    used: list
    streams: list
    spikes: list[torch.Tensor]  # [T, H] per stream
    levels: dict  # Skip -> list of [T, N] per stream


def run_evaluation(net, sessions: dict, triples, per_row: bool, warm: int, skips) -> Evaluation:
    """The streams of ``triples``, fed a few at a time as one padded batch (as evaluate.run_streams)."""
    used, streams = streams_of(sessions, triples, per_row, warm)
    spikes, levels = [], {skip: [] for skip in skips}
    with torch.no_grad():
        for g in range(0, len(streams), STREAMS_PER_BATCH):
            group = streams[g:g + STREAMS_PER_BATCH]
            lengths = [st.end - st.feed for st in group]
            x = np.zeros((len(group), max(lengths), used[0].x.shape[1]), dtype=np.float32)
            for b, st in enumerate(group):
                x[b, :lengths[b]] = used[st.session].x[st.feed:st.end]
            m = net.encode(torch.from_numpy(x))
            s = net.spikes(net.received(m))
            spikes += [s[b, :n] for b, n in enumerate(lengths)]
            for skip in skips:
                h = skip_levels(net, m, skip)[0]
                levels[skip] += [h[b, :n] for b, n in enumerate(lengths)]
    return Evaluation(used, streams, spikes, levels)


def membranes(evaluation: Evaluation, readout) -> list[np.ndarray]:
    """The readout's membrane [T, C] on every stream (the streams batched as in run_evaluation)."""
    out = []
    with torch.no_grad():
        for g in range(0, len(evaluation.streams), STREAMS_PER_BATCH):
            group = evaluation.spikes[g:g + STREAMS_PER_BATCH]
            s = group[0].new_zeros(len(group), max(len(x) for x in group), group[0].shape[1])
            for b, x in enumerate(group):
                s[b, :len(x)] = x
            o = readout(s).numpy()
            out += [o[b, :len(x)] for b, x in enumerate(group)]
    return out


def skip_scores(evaluation: Evaluation, recal: Fit, skip: Skip) -> list[np.ndarray]:
    """V z [T, C] on every stream."""
    with torch.no_grad():
        return [(recal.skip_features(h) @ recal.V.T).numpy() for h in evaluation.levels[skip]]


def scored(evaluation: Evaluation, *parts: list[np.ndarray]):
    """The decisions table of the sum of ``parts`` (membranes and skip scores, one array per stream each)."""
    return decisions(evaluation.used, evaluation.streams, [sum(p) for p in zip(*parts)])


def declared_counts(sessions: dict, sources: list[tuple[int, int]], reps: list[int], per_row: bool,
                    n_classes: int) -> torch.Tensor:
    """The declared calibration schedule as samples per class [C]: rest (class 0) at its count over the repetitions
    ``reps`` of the source sessions, every gesture at the mean gesture count there. No target label is used."""
    used, streams = streams_of({key: sessions[key] for key in sources}, [(*key, r) for key in sources for r in reps],
                               per_row, 0)
    labels = torch.cat([torch.from_numpy(used[st.session].y[st.feed:st.end]) for st in streams])
    counts = torch.bincount(labels[labels >= 0], minlength=n_classes).float()
    if not bool((counts > 0).all()):
        raise ValueError(f"a class is missing from the source repetitions {reps}: {counts.tolist()}")
    return torch.cat([counts[:1], counts[1:].mean().expand(n_classes - 1)])


def source_floors(net, sessions: dict, sources: list[tuple[int, int]], ks: list[int], per_row: bool, burn: int,
                  skip: Skip, fraction: float) -> dict:
    """{k: the log floor of every stage the skip path reads [N]}: ``fraction`` x its mean level at the labelled
    decision points of the first k repetitions of the source sessions; NaN for a stage whose mean there is not
    positive (left out of the skip path before the read). No target data is used. One pass over the first max(ks)
    repetitions."""
    used, streams = streams_of({key: sessions[key] for key in sources},
                               [(*key, r) for key in sources for r in range(1, max(ks) + 1)], per_row, 0)
    total, points = dict.fromkeys(ks, 0), dict.fromkeys(ks, 0)
    with torch.no_grad():
        for st in streams:
            ses = used[st.session]
            y = ses.y[st.feed:st.end]
            rep = repetitions(ses, st)
            h = skip_levels(net, net.encode(torch.from_numpy(ses.x[st.feed:st.end])[None]), skip)[0][0]
            for k in ks:
                at = torch.from_numpy(decision_points(len(y), burn, y) & (rep <= k))
                total[k] = total[k] + h[at].double().sum(0)
                points[k] += int(at.sum())
    return {k: torch.where(total[k] / points[k] > 0, fraction * total[k] / points[k], torch.nan).float() for k in ks}
