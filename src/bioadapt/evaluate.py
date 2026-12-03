"""Sessions as continuous streams: the Normaliser, the per-sample labels, the runs of rows a net is trained or
scored on, the decision every 10 ms on them, and the scores of those decisions."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import FLAT_RATIO

EVERY_MS = 10  # a decision every 10 ms
STREAMS_PER_BATCH = 8  # scoring streams run 8 at a time: small GPU memory, same outputs


@dataclass
class Session:
    """One recording session, z-scored. x: float32 [time, channel]; y: int64 [time], the label of each sample
    (-1 outside every row); row_start: int64 [time], the start of the row each sample is in; labels: the label table;
    subject, session: which recording it is."""
    x: np.ndarray
    y: np.ndarray
    row_start: np.ndarray
    labels: pd.DataFrame
    subject: int = 0
    session: int = 0


def per_sample(labels: pd.DataFrame, n: int):
    """Label and row start of every sample of a session of ``n`` samples: two int64 arrays [n] (-1 outside rows)."""
    y, row_start = np.full(n, -1, dtype=np.int64), np.full(n, -1, dtype=np.int64)
    for label, start, end in labels[["label", "start", "end"]].itertuples(index=False):
        y[start:end], row_start[start:end] = label, start
    return y, row_start


def row_runs(labels: pd.DataFrame, keep: np.ndarray, per_row: bool) -> list[tuple[int, int]]:
    """Sample ranges (start, end) of the maximal runs of consecutive kept rows; with ``per_row`` every kept row alone.

    labels: one session's label table (rows in time order); keep: bool [row]. Two kept rows join only if the first
    ends where the second starts, so a gap in the recording also splits a run.
    """
    runs = []
    for (start, end), k in zip(labels[["start", "end"]].to_numpy(), keep):
        if not k:
            continue
        if runs and not per_row and runs[-1][1] == start:
            runs[-1] = (runs[-1][0], int(end))  # extend the current run
        else:
            runs.append((int(start), int(end)))
    return runs


@dataclass(frozen=True)
class Stream:
    """A stretch of one session fed to the net in one go: samples [feed, end) are fed, [score, end) are scored."""
    session: int  # index in the list of sessions
    feed: int
    score: int
    end: int


@dataclass
class Normaliser:
    """A per-channel z-score ``(x - mean) / std``, fitted on the Training Set only and applied unchanged to every set,
    so nothing about a Target Session or a held-out subject reaches the net through preprocessing."""
    mean: np.ndarray  # [channel]
    std: np.ndarray  # [channel]; a flat channel holds 1

    @classmethod
    def fit(cls, raw: dict, train_triples, per_row: bool) -> "Normaliser":
        """Mean and std per channel over the samples of the rows in ``train_triples``.

        raw: (subject, session) -> (signal [channel, time], labels). A channel whose std is at most FLAT_RATIO of the
        median channel std (a dead electrode) gets std 1, so it is left as it is instead of divided by zero.
        """
        train_triples = set(train_triples)
        parts = []
        for (subject, session), (signal, labels) in sorted(raw.items()):
            keep = np.array([(subject, session, r) in train_triples for r in labels.repetition])  # bool [row]
            parts += [signal[:, s:e] for s, e in row_runs(labels, keep, per_row=False)]
        samples = np.concatenate(parts, axis=1)[None].astype(np.float64)  # [1, channel, time]
        count = samples.shape[0] * samples.shape[2]
        mean = samples.sum(axis=(0, 2)) / count
        std = np.sqrt(np.maximum((samples ** 2).sum(axis=(0, 2)) / count - mean ** 2, 0))
        return cls(mean.astype(np.float32), np.where(std <= FLAT_RATIO * np.median(std), 1.0, std).astype(np.float32))

    def apply(self, signal: np.ndarray) -> np.ndarray:
        """signal [channel, time] -> float32 [channel, time]."""
        return ((signal - self.mean[:, None]) / self.std[:, None]).astype(np.float32)

    @classmethod
    def load(cls, path: Path) -> "Normaliser":
        stored = json.loads(Path(path).read_text())
        return cls(np.array(stored["mean"], dtype=np.float32), np.array(stored["std"], dtype=np.float32))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()}, indent=2))


def to_session(signal: np.ndarray, labels: pd.DataFrame, normaliser: Normaliser, subject: int, session: int) -> Session:
    """Z-score one raw session and add its per-sample labels: signal [channel, time] -> Session (x [time, channel])."""
    x = np.ascontiguousarray(normaliser.apply(signal).T)
    y, row_start = per_sample(labels, x.shape[0])
    return Session(x, y, row_start, labels, subject, session)


def predict(model, sessions: dict, triples, per_row: bool, warm: int, device) -> tuple[pd.DataFrame, float]:
    """A decision every 10 ms on the rows in ``triples``, and the send-on-delta events per ms (0 when it is off).

    sessions: (subject, session) -> Session; triples: (subject, session, repetition) rows of one set; warm: samples
    fed before each stretch and not scored (DB6 only). Returns one row per decision point: subject, session,
    repetition, label, pred. Each session's rows are fed in contiguous runs, the net's state running through them.
    """
    used, streams = streams_of(sessions, triples, per_row, warm)
    outputs, events_per_ms = run_streams(model, used, streams, device)
    return decisions(used, streams, outputs), events_per_ms


def streams_of(sessions: dict, triples, per_row: bool, warm: int) -> tuple[list[Session], list[Stream]]:
    """The sessions that hold the rows in ``triples`` and one Stream per maximal run of those rows.

    Each Stream is fed from ``warm`` samples before its first row (clipped at the session start; no warm-up when
    every row is its own recording). Its ``session`` is its place in the returned list of sessions.
    """
    triples = {tuple(t) for t in triples}  # tuples, even if a JSON round trip made lists
    keys = sorted({(u, s) for u, s, _ in triples})
    used, streams = [sessions[key] for key in keys], []
    for i, (u, s) in enumerate(keys):
        reps = {r for v, t, r in triples if (v, t) == (u, s)}
        keep = used[i].labels.repetition.isin(reps).to_numpy()
        for start, end in row_runs(used[i].labels, keep, per_row):
            streams.append(Stream(i, start if per_row else max(0, start - warm), start, end))
    return used, streams


def run_streams(model, sessions: list[Session], streams: list[Stream], device) -> tuple[list[np.ndarray], float]:
    """Feed every stream to the net, a few at a time as one padded batch (zeros after each end, which cannot reach
    back in time). Returns the output of each stream on its fed samples (a list of float32 [end - feed, class]) and
    the send-on-delta events per fed step (0 when it is off; padding left out)."""
    model.eval()
    outputs, events, steps = [], 0.0, 0
    for g in range(0, len(streams), STREAMS_PER_BATCH):
        group = streams[g:g + STREAMS_PER_BATCH]
        lengths = [st.end - st.feed for st in group]
        x = np.zeros((len(group), max(lengths), sessions[0].x.shape[1]), dtype=np.float32)  # [stream, time, channel]
        for b, st in enumerate(group):
            x[b, :lengths[b]] = sessions[st.session].x[st.feed:st.end]
        with torch.no_grad():
            out = model(torch.from_numpy(x).to(device)).cpu().numpy()  # [stream, time, class]
        outputs += [out[b, :n] for b, n in enumerate(lengths)]
        steps += sum(lengths)
        if model.delta_step is not None:
            fed = torch.arange(x.shape[1], device=device)[None] < torch.tensor(lengths, device=device)[:, None]
            events += float(model.events[fed].sum())
    return outputs, events / steps


def decisions(sessions: list[Session], streams: list[Stream], outputs: list[np.ndarray]) -> pd.DataFrame:
    """One row per decision point (every 10 ms of the scored part of each stream): subject, session, repetition,
    label, pred (argmax of the output at that step)."""
    tables = []
    for st, out in zip(streams, outputs):
        ses = sessions[st.session]
        points = np.arange(st.score + EVERY_MS - 1, st.end, EVERY_MS)  # sample indices, in the session
        repetition = pd.Series(ses.row_start[points]).map(dict(zip(ses.labels.start, ses.labels.repetition))).to_numpy()
        tables.append(pd.DataFrame({"subject": ses.subject, "session": ses.session, "repetition": repetition,
                                    "label": ses.y[points], "pred": out[points - st.feed].argmax(axis=1)}))
    return pd.concat(tables, ignore_index=True)


def scores(table: pd.DataFrame) -> dict:
    """Balanced accuracy, accuracy and macro-F1 of a decision table, in %."""
    pred, label = table.pred.to_numpy(), table.label.to_numpy()
    return {"balanced_accuracy": 100 * balanced_accuracy(pred, label), "accuracy": 100 * float((pred == label).mean()),
            "macro_f1": 100 * macro_f1(pred, label)}


def balanced_accuracy(pred: np.ndarray, label: np.ndarray) -> float:
    """Mean over the classes present in ``label`` of the fraction of each class's points predicted correctly."""
    return float(np.mean([(pred[label == c] == c).mean() for c in np.unique(label)]))


def macro_f1(pred: np.ndarray, label: np.ndarray) -> float:
    """Mean over the classes present in ``label`` of each class's F1 = 2 tp / (2 tp + fp + fn)."""
    f1s = []
    for c in np.unique(label):
        tp = np.sum((pred == c) & (label == c))
        fp = np.sum((pred == c) & (label != c))
        fn = np.sum((pred != c) & (label == c))
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))
