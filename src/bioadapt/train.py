"""Training: the net learns from random contiguous crops of whole sessions.

    training runs   the Split's Training triples -> every maximal run of consecutive training rows of a session
    one epoch       about every training sample once, as random crops of ``chunk_ms`` inside one run, stacked into
                    batches x [batch, time, channel]; the loss is a class-weighted cross-entropy on the output at
                    every step after the first ``burn_ms`` of each crop (the state is still filling up)
    after an epoch  the Validation score; the best epoch's weights are kept and restored at the end

A crop never leaves one run of training rows, so it never touches a validation sample.

Send-on-delta in training (``network.delta_rel`` > 0): before every epoch, before every Validation score and after
the best epoch is restored, ``calibrate_delta`` sets the event size to delta_rel x each encoder stage's spread on
training crops, so the net trains and is scored on the event staircase it will be used with.
"""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import row_runs

N_CALIBRATION_CROPS = 64  # training crops that measure each trace's spread for send-on-delta (64 s at 1 s crops)


def train(model, sessions: dict, train_triples, validate, n_classes: int, cfg, per_row: bool, seed: int,
          device) -> list[dict]:
    """Train ``model`` on crops of the Training rows; keep and restore the best Validation epoch.

    sessions: (subject, session) -> Session, z-scored. train_triples: the Split's Training (subject, session,
    repetition) triples. validate: model -> Validation balanced accuracy in %. cfg: the training settings;
    seed: for the crops and the jitter. Returns one record per epoch: epoch, train_loss, val_balanced_accuracy (%),
    seconds, spike_rate.
    """
    rng = np.random.default_rng(seed)
    runs = training_runs(sessions, train_triples, per_row)
    weights = class_weights(sessions, runs, n_classes).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs) if cfg.cosine else None

    curves, best, best_state = [], -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        start = time.perf_counter()
        calibrate_delta(model, sessions, runs, cfg.chunk_ms, cfg.burn_ms, device)
        loss, rate = train_epoch(model, opt, sessions, runs, weights, rng, device, cfg)
        if sched:
            sched.step()
        calibrate_delta(model, sessions, runs, cfg.chunk_ms, cfg.burn_ms, device)  # the weights moved this epoch
        val = validate(model)
        curves.append({"epoch": epoch, "train_loss": loss, "val_balanced_accuracy": val,
                       "seconds": time.perf_counter() - start, "spike_rate": rate})
        print(f"  epoch {epoch:2d}/{cfg.epochs}  loss {loss:.3f}  val {val:.1f}  {time.perf_counter() - start:.0f}s", flush=True)
        if val > best:
            best, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    calibrate_delta(model, sessions, runs, cfg.chunk_ms, cfg.burn_ms, device)  # the event size of the kept weights
    return curves


def train_epoch(model, opt, sessions, runs, weights, rng, device, cfg) -> tuple[float, float]:
    """One epoch: about every training sample once, as random crops. Returns the mean loss and the hidden layer's
    mean spike rate.

    At 1 kHz ms = samples. ``cfg.max_chunks`` caps the crops of the epoch, for smoke tests (0 = no cap).
    """
    model.train()
    n_chunks = int(np.ceil(sum(e - s for _, s, e in runs) / cfg.chunk_ms))
    if cfg.max_chunks:
        n_chunks = min(n_chunks, cfg.max_chunks)
    crops = sample_crops(runs, cfg.chunk_ms, n_chunks, rng)
    losses, rates = [], []
    for b in range(0, len(crops), cfg.batch):
        x, y = make_batch(sessions, crops[b:b + cfg.batch], cfg.chunk_ms, cfg.burn_ms)
        if cfg.channel_jitter > 0:
            x = jitter_channels(x, cfg.channel_jitter, rng)
        logits = model(x.to(device))  # [batch, time, class]
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten(), weight=weights, ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.clamp_()
        losses.append(loss.item())
        rates.append(model.rate)
    return float(np.mean(losses)), float(np.mean(rates))


def training_runs(sessions: dict, train_triples, per_row: bool) -> list[tuple[tuple[int, int], int, int]]:
    """Every maximal run of training rows: a list of ((subject, session), start, end) in samples.

    per_row: every row its own recording (GrabMyo), so runs are single rows.
    """
    train_triples = {tuple(t) for t in train_triples}  # tuples, even if a JSON round trip made lists
    runs = []
    for (subject, session), ses in sorted(sessions.items()):
        keep = np.array([(subject, session, r) in train_triples for r in ses.labels.repetition])  # bool [row]
        runs += [((subject, session), s, e) for s, e in row_runs(ses.labels, keep, per_row)]
    return runs


def sample_crops(runs, chunk: int, n: int, rng: np.random.Generator) -> list[tuple]:
    """``n`` random crops (session, start, length) of ``chunk`` samples, each inside one training run.

    A run is picked with probability proportional to its length, so every sample is about equally likely to be seen;
    a run shorter than ``chunk`` is taken whole.
    """
    lengths = np.array([e - s for _, s, e in runs], dtype=np.float64)
    crops = []
    for r in rng.choice(len(runs), size=n, p=lengths / lengths.sum()):
        i, s, e = runs[r]
        length = min(chunk, e - s)
        crops.append((i, int(rng.integers(s, e - length + 1)), length))
    return crops


def make_batch(sessions, crops, chunk: int, burn: int):
    """Stack crops into a batch: x float32 [batch, chunk, channel], y int64 [batch, chunk].

    y is -1 (not scored) on the first ``burn`` steps of each crop and on the padding after a short crop's end.
    """
    n_ch = sessions[crops[0][0]].x.shape[1]
    x = np.zeros((len(crops), chunk, n_ch), dtype=np.float32)
    y = np.full((len(crops), chunk), -1, dtype=np.int64)
    for b, (i, s, length) in enumerate(crops):
        x[b, :length] = sessions[i].x[s:s + length]
        y[b, burn:length] = sessions[i].y[s + burn:s + length]
    return torch.from_numpy(x), torch.from_numpy(y)


def jitter_channels(x: torch.Tensor, a: float, rng: np.random.Generator) -> torch.Tensor:
    """Augmentation: every channel of every crop times its own gain exp(U(-a, a)). x: [batch, time, channel]."""
    gains = np.exp(rng.uniform(-a, a, size=(x.shape[0], 1, x.shape[2]))).astype(np.float32)  # [batch, 1, channel]
    return x * torch.from_numpy(gains)


def class_weights(sessions, runs, n_classes: int) -> torch.Tensor:
    """Inverse class frequency over the training samples, ``total / (classes * count)``; absent class: 0."""
    counts = np.zeros(n_classes)
    for i, s, e in runs:
        counts += np.bincount(sessions[i].y[s:e], minlength=n_classes)
    return torch.tensor(np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0), dtype=torch.float32)


def calibrate_delta(model, sessions, runs, chunk: int, burn: int, device) -> None:
    """Send-on-delta on: set the net's event size to ``delta_rel`` x each trace's spread. Does nothing at 0."""
    if model.delta_rel > 0:
        model.set_delta(model.delta_rel * trace_std(model, sessions, runs, chunk, burn, device))


def trace_std(model, sessions, runs, chunk: int, burn: int, device) -> torch.Tensor:
    """Standard deviation of every encoder trace over N_CALIBRATION_CROPS training crops, after each crop's burn-in.

    The crops are drawn with seed 0, so the same net always gets the same answer. Returns float [I*K], at least
    1e-6 (a flat trace would give a zero event size).
    """
    crops = sample_crops(runs, chunk, N_CALIBRATION_CROPS, np.random.default_rng(0))
    x, y = make_batch(sessions, crops, chunk, burn)  # y is -1 on burn-in and padding
    with torch.no_grad():
        h = model.encode(x.to(device))  # [crop, chunk, I*K]
    return h[y.to(device) >= 0].std(0).clamp(min=1e-6)
