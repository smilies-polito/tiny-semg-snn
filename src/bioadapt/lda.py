"""The LDA baseline: retrained on each target session's first k repetitions only, scored on the same Evaluation
Set as the network with a decision every 10 ms (on GrabMyo, where every trial is its own recording, from the first
full 200 ms window of each trial). Writes <runs_dir>/<dataset>/lda/subject<s>.json.

Features: the four time-domain features of Hudgins et al. on every channel (mean absolute value, waveform length,
zero crossings, slope sign changes) over 200 ms windows ending at the decision point, on the prepared 1 kHz recording
high-passed at 20 Hz (4th-order Butterworth, zero phase, per recording). ZC and SSC count only crossings larger than
ZC_THRESHOLD x the channel's standard deviation in that recording. LDA: class means, pooled covariance with RIDGE x its
mean variance on the diagonal, class priors from the fitting data; features standardised on the fitting data.
"""
import json
from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from scipy.signal import butter, sosfiltfilt

from .data import data_root, load_session, prepared_dir

WINDOW, EVERY = 200, 10  # ms
ZC_THRESHOLD = 0.01
RIDGE = 1e-3
HIGH_PASS = butter(4, 20, "highpass", fs=1000, output="sos")


def lda(cfg: DictConfig) -> Path:
    d, proto = cfg.dataset, cfg.dataset.protocol
    prepared = prepared_dir(data_root(cfg.data_root), d.name, d.sampling_rate)
    out = Path(cfg.runs_dir) / d.name / "lda"
    out.mkdir(parents=True, exist_ok=True)
    for subject in range(1, d.n_subjects + 1):
        rows = []
        for session in proto.target_sessions:
            if session in proto.never_target_sessions.get(subject, []):
                continue
            data = features_of(*load_session(prepared, subject, session, d.channel_group), d.recording_per_row)
            test = pick(data, list(proto.evaluation_reps))
            for k in proto.ks:
                acc, bal = fit_score(pick(data, sorted(set(data["rep"]))[:k]), test)
                rows.append({"session": session, "role": role(cfg, subject, session), "k": k, "accuracy": acc,
                             "balanced_accuracy": bal})
        (out / f"subject{subject}.json").write_text(json.dumps(rows, indent=1))
        print(f"  {d.name} subject {subject}: " + " ".join(f"s{r['session']}k{r['k']} {r['accuracy']:.1f}" for r in rows),
              flush=True)
    return out


def role(cfg, subject: int, session: int) -> str:
    """As protocol.build_split."""
    tuning = subject in cfg.dataset.tuning_subjects or session == cfg.dataset.protocol.tune_session
    return "tune" if tuning else "report"


def features_of(signal: np.ndarray, labels, per_row: bool) -> dict:
    """Features at every decision point of every label row: {"X": [point, 4 x channel], "y", "rep"}."""
    signal = signal.T  # [time, channel]
    X, y, rep = [], [], []
    if not per_row:
        cum = cumulative(sosfiltfilt(HIGH_PASS, signal.astype(np.float64), axis=0))  # one recording
    for label, r, start, end in labels[["label", "repetition", "start", "end"]].itertuples(index=False):
        if per_row:  # every row its own recording: the first decision 199 ms after its start
            if end - start < WINDOW + EVERY:
                continue
            cum, offset, first = cumulative(sosfiltfilt(HIGH_PASS, signal[start:end].astype(np.float64), axis=0)), \
                start, WINDOW - 1
        else:  # the window reaches back into the previous row
            offset, first = 0, max(start, WINDOW - 1)
        points = np.arange(first, end - offset, EVERY)
        X.append(window_features(cum, points, WINDOW))
        y.append(np.full(len(points), label))
        rep.append(np.full(len(points), r))
    return {"X": np.concatenate(X), "y": np.concatenate(y), "rep": np.concatenate(rep)}


def cumulative(x: np.ndarray) -> dict:
    """Running sums for O(1) window features: |x|, |dx|, zero crossings and slope sign changes above threshold."""
    thr = ZC_THRESHOLD * x.std(0)
    dx = np.diff(x, axis=0, prepend=x[:1])
    zc = (np.sign(x[1:]) != np.sign(x[:-1])) & (np.abs(x[1:] - x[:-1]) >= thr)
    ssc = ((dx[1:-1] * dx[2:]) < 0) & ((np.abs(dx[1:-1]) >= thr) | (np.abs(dx[2:]) >= thr))
    zc_at, ssc_at = np.zeros_like(x), np.zeros_like(x)  # each event at the sample where it happens
    zc_at[1:], ssc_at[1:-1] = zc, ssc
    return {k: np.vstack([np.zeros((1, x.shape[1])), np.cumsum(v, 0)])
            for k, v in {"mav": np.abs(x), "wl": np.abs(dx), "zc": zc_at, "ssc": ssc_at}.items()}


def window_features(cum: dict, points: np.ndarray, window: int) -> np.ndarray:
    """Features of the windows (t - window, t] for every t in ``points``, clipped at the start of the recording:
    [point, 4 x channel]. MAV and WL are means; ZC and SSC are counts, scaled to a full window when clipped."""
    hi = points + 1
    lo = np.maximum(hi - window, 0)
    n = (hi - lo)[:, None].astype(np.float64)
    return np.hstack([(c[hi] - c[lo]) / (n if k in ("mav", "wl") else n / window) for k, c in cum.items()])


def pick(data: dict, reps) -> dict:
    keep = np.isin(data["rep"], reps)
    return {k: v[keep] for k, v in data.items()}


def fit_score(train: dict, test: dict) -> tuple[float, float]:
    """(accuracy, balanced accuracy) in % of the LDA fitted on ``train`` on ``test``."""
    mean, std = train["X"].mean(0), train["X"].std(0) + 1e-12
    X, Z, y = (train["X"] - mean) / std, (test["X"] - mean) / std, train["y"]
    classes = np.unique(y)
    means = np.stack([X[y == c].mean(0) for c in classes])
    centred = X - means[np.searchsorted(classes, y)]
    cov = centred.T @ centred / len(X)
    cov = cov + RIDGE * np.trace(cov) / len(cov) * np.eye(len(cov))
    w = np.linalg.solve(cov, means.T)  # [feature, class]
    b = -0.5 * np.sum(means.T * w, 0) + np.log(np.bincount(np.searchsorted(classes, y)) / len(y))
    pred = classes[np.argmax(Z @ w + b, 1)]
    acc = 100 * float((pred == test["y"]).mean())
    bal = 100 * float(np.mean([(pred[test["y"] == c] == c).mean() for c in np.unique(test["y"])]))
    return acc, bal
