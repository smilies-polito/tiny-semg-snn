"""The cross-session protocol: for one subject, which (subject, session, repetition) triples train, validate,
calibrate and are scored.

    source sessions   repetitions not in validation_reps train, validation_reps validate (choose the epoch)
    target sessions   the first k repetitions calibrate, evaluation_reps are scored (the same for every k);
                      a target session is "tune" (it chooses the recalibration's settings: DB6 session 6, every target
                      session of a GrabMyo Tuning Subject) or "report" (its scores are the paper's)

Pure logic: metadata in, a Split out. ``validate_split`` guarantees the sets never share a triple.
"""
from dataclasses import dataclass

import pandas as pd

Triple = tuple[int, int, int]  # (subject, session, repetition)


@dataclass
class TargetSession:
    subject: int
    session: int
    reps: list[int]  # the session's repetitions in order; the first k calibrate
    evaluation: list[Triple]
    role: str  # "tune" or "report"

    def calibration(self, k: int) -> list[Triple]:
        """The first ``k`` repetitions of the session."""
        return [(self.subject, self.session, r) for r in self.reps[:k]]


@dataclass
class Split:
    train: list[Triple]
    validation: list[Triple]
    target_sessions: list[TargetSession]


def build_split(params, meta: pd.DataFrame, subject: int, tuning_subjects) -> Split:
    """params: the dataset's ``protocol`` block; meta: one row per label-table row of the subject's sessions
    (columns subject, session, repetition); tuning_subjects: the dataset's Tuning Subjects."""
    have = {(u, s, r) for u, s, r in zip(meta.subject, meta.session, meta.repetition) if u == subject}
    present = {s for _, s, _ in have}
    for s in [*params.source_sessions, *params.target_sessions]:
        if s not in present:
            raise ValueError(f"session {s} is missing from subject {subject}'s data")
    source = sorted(t for t in have if t[1] in params.source_sessions)
    val_reps = set(params.validation_reps)
    gaps = set(params.never_target_sessions.get(subject, []))
    targets = []
    for s in params.target_sessions:
        if s in gaps:
            continue
        reps = sorted(r for _, t, r in have if t == s)
        role = "tune" if subject in tuning_subjects or s == params.tune_session else "report"
        targets.append(TargetSession(subject, s, reps, [(subject, s, r) for r in reps if r in params.evaluation_reps],
                                     role))
    split = Split([t for t in source if t[2] not in val_reps], [t for t in source if t[2] in val_reps], targets)
    validate_split(split, max(params.ks))
    return split


def validate_split(split: Split, k_max: int) -> None:
    """Raise if any triple is in two of train / validation / calibration (k_max reps) / evaluation."""
    for t in split.target_sessions:
        flat = [*split.train, *split.validation, *t.calibration(k_max), *t.evaluation]
        if len(flat) != len(set(flat)):
            raise ValueError(f"subject {t.subject} target session {t.session}, k={k_max}: sets overlap")
