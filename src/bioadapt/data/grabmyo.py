"""GrabMyo (PhysioNet v1.1.0): download the raw files and convert them to the prepared format.

Run once (from the repo root)::

    python -m bioadapt.data.grabmyo download [--subjects 1 2] [--data-root DIR]
    python -m bioadapt.data.grabmyo prepare  [--subjects 1 2] [--rate 1000] [--data-root DIR]

Raw layout (PhysioNet calls subjects "participants")::

    raw/MotionSequence.txt, subject-info.csv, SHA256SUMS.txt, ...
    raw/Session<i>/session<i>_participant<j>/session<i>_participant<j>_gesture<k>_trial<t>.{hea,dat}

One WFDB record per (session, subject, gesture, trial): 5 s at 2048 Hz, 32 columns, of which 28 are
electrodes (forearm F1-F16, wrist W1-W12) and 4 are unused (U1-U4). Gestures are numbered 1-17 as in
``MotionSequence.txt``, with 17 = Rest. Trials 1-7 are the repetitions.

Prepared output (format in ``bioadapt.data``): per subject and session, the 119 trial files resampled
and joined end to end into one float32 ``[28, time]`` array, plus a label table with one row per trial.
The order of the rows (gesture 1 trials 1-7, gesture 2 ...) is only a storage order: each trial is its
own recording, and windows are never cut across rows.
"""
import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from . import (
    LABEL_COLUMNS,
    channel_anomalies,
    data_root,
    fetch,
    prepared_dir,
    read_manifest,
    resample,
    write_manifest,
    write_session,
)

NAME = "grabmyo"
VERSION = "1.1.0"
# PhysioNet's own open-data bucket on AWS S3, listed on https://physionet.org/content/grabmyo/1.1.0/:
# the same files as https://physionet.org/files/grabmyo/1.1.0/, but much faster (physionet.org served
# ~40 KB/s per file when this was written). Every file is checked against PhysioNet's SHA256SUMS.txt.
BASE_URL = f"https://physionet-open.s3.amazonaws.com/grabmyo/{VERSION}/"
NATIVE_HZ = 2048
N_SUBJECTS = 43
SESSIONS = [1, 2, 3]  # recorded on days 1, 8 and 29
N_GESTURES = 17  # native ids 1-17, including Rest
N_TRIALS = 7  # trials = repetitions, 1-7
REST_NATIVE = 17

# Gesture names in native order 1-17, as listed in MotionSequence.txt. Preparation checks the file
# against this list and stops on any difference: a wrong order would silently mislabel every window.
GESTURE_NAMES = [
    "Lateral Prehension", "Thumb Adduction", "Thumb and Little Finger Opposition",
    "Thumb and Index Finger Opposition", "Thumb and Index Finger Extension",
    "Thumb and Little Finger Extension", "Index and Middle Finger Extension", "Little Finger Extension",
    "Index Finger Extension", "Thumb Finger Extension", "Wrist Extension", "Wrist Flexion",
    "Forearm Supination", "Forearm Pronation", "Hand Open", "Hand Close", "Rest",
]
# Class ids: rest is class 0 (as in every dataset), gestures 1-16 keep their number.
# NATIVE_CLASS_IDS[c] is the native gesture id of class c.
NATIVE_CLASS_IDS = [REST_NATIVE, *range(1, REST_NATIVE)]
CLASS_NAMES = ["rest", *GESTURE_NAMES[:16]]

# The 32 header columns in file order (0-based); U1-U4 are unused and dropped (columns 16, 23, 24, 31).
COLUMN_NAMES = (
    [f"F{i}" for i in range(1, 17)] + ["U1"] + [f"W{i}" for i in range(1, 7)] + ["U2", "U3"]
    + [f"W{i}" for i in range(7, 13)] + ["U4"]
)
KEPT_COLUMNS = [i for i, n in enumerate(COLUMN_NAMES) if not n.startswith("U")]
CHANNEL_NAMES = [COLUMN_NAMES[i] for i in KEPT_COLUMNS]  # F1-F16, W1-W12: 28 channels
# Channel groups: name -> channel indices into CHANNEL_NAMES. forearm matches LibEMG's cross-day benchmark.
CHANNEL_GROUPS = {"forearm": list(range(16)), "wrist": list(range(16, 28)), "all": list(range(28))}


# ---- Download ------------------------------------------------------------------------------------

def _subject_of(path: str) -> int | None:
    """Subject id of a raw file path such as ``Session1/session1_participant7/...``, None for top-level files."""
    m = re.search(r"_participant(\d+)/", path)
    return int(m.group(1)) if m else None


def check_download(raw: Path, subjects: list[int]) -> None:
    """Check the raw folder holds the full expected layout for ``subjects``; raise listing what is missing.

    Expected per subject: 3 sessions x 17 gestures x 7 trials, each a ``.hea`` + ``.dat`` pair, plus
    ``MotionSequence.txt`` at the top level.
    """
    problems = [] if (raw / "MotionSequence.txt").exists() else ["MotionSequence.txt missing"]
    for s in subjects:
        for session in SESSIONS:
            folder = raw / f"Session{session}" / f"session{session}_participant{s}"
            for ext in ("hea", "dat"):
                n = len(list(folder.glob(f"*_gesture*_trial*.{ext}")))
                if n != N_GESTURES * N_TRIALS:
                    problems.append(f"subject {s} session {session}: {n} .{ext} files, expected {N_GESTURES * N_TRIALS}")
    if problems:
        raise RuntimeError("GrabMyo download incomplete:\n  " + "\n  ".join(problems))


def download(raw: Path, subjects: list[int] | None = None, workers: int = 8) -> None:
    """Mirror GrabMyo v1.1.0 from PhysioNet into ``raw`` (all subjects, or only ``subjects``).

    The file list and checksums come from PhysioNet's ``SHA256SUMS.txt``, saved in ``raw`` on the first
    run. Files already at their final path are skipped, so a repeated download does nothing (not even a
    network request) and an interrupted one resumes. Top-level files (``MotionSequence.txt``, ...) are
    always fetched. Ends by checking the expected file counts.
    """
    raw.mkdir(parents=True, exist_ok=True)
    sums = raw / "SHA256SUMS.txt"
    if not sums.exists():
        fetch(BASE_URL + "SHA256SUMS.txt", sums, sha256=None)
    entries = [line.split(" ", 1) for line in sums.read_text().splitlines() if line.strip()]  # [sha, path]
    wanted = [(sha, p) for sha, p in entries if subjects is None or _subject_of(p) in (None, *subjects)]
    todo = [(sha, p) for sha, p in wanted if not (raw / p).exists()]
    print(f"GrabMyo: {len(wanted)} files wanted, {len(wanted) - len(todo)} already present, {len(todo)} to fetch")
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda e: fetch(BASE_URL + e[1], raw / e[1], e[0]), todo), start=1):
            if i % 200 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} fetched")
    check_download(raw, subjects or list(range(1, N_SUBJECTS + 1)))
    print("GrabMyo: download complete and checked")


# ---- Prepare -------------------------------------------------------------------------------------

def read_motion_sequence(raw: Path) -> list[str]:
    """Gesture names in native order from ``MotionSequence.txt`` (a MATLAB cell array: ``{'Lateral Prehension'},...``)."""
    return re.findall(r"\{'([^']*)'\}", (raw / "MotionSequence.txt").read_text())


def check_class_order(raw: Path) -> None:
    """Stop with a clear message if ``MotionSequence.txt`` differs from ``GESTURE_NAMES`` (order or names)."""
    found = read_motion_sequence(raw)
    if found != GESTURE_NAMES:
        diffs = [f"  {i}: expected {e!r}, file says {f!r}"
                 for i, (e, f) in enumerate(zip(GESTURE_NAMES, found), start=1) if e != f]
        if len(found) != len(GESTURE_NAMES):
            diffs.append(f"  the file lists {len(found)} gestures, expected {len(GESTURE_NAMES)}")
        raise ValueError(
            f"GrabMyo class order mismatch in {raw / 'MotionSequence.txt'}; preparation stopped.\n" + "\n".join(diffs)
        )


def read_trial(record: Path) -> np.ndarray:
    """One trial at the native rate, unused columns dropped: float32 [28, time] (time = 10240 for 5 s).

    record: the path without extension (``.../session1_participant1_gesture1_trial1``). Stops if the
    header's rate or column names are not the documented ones.
    """
    rec = wfdb.rdrecord(str(record))  # p_signal: physical units (mV), [time, 32]
    if rec.fs != NATIVE_HZ or rec.sig_name != COLUMN_NAMES:
        raise ValueError(f"{record}: unexpected header (fs={rec.fs}, columns={rec.sig_name})")
    return rec.p_signal[:, KEPT_COLUMNS].T.astype(np.float32)  # .T: [time, channel] -> [channel, time]


def subjects_in(raw: Path) -> list[int]:
    """Subject ids with at least one session folder in ``raw``."""
    return sorted({int(p.name.split("participant")[1]) for p in raw.glob("Session*/session*_participant*") if p.is_dir()})


def prepare_session(folder: Path, subject: int, session: int, rate: int):
    """Read, resample and join one session's trials.

    Returns (signal float32 [28, time] at ``rate``, label table, anomaly dict for this session).
    Missing trial files are skipped and listed under ``missing_repetitions`` (class name -> trials).
    """
    pieces, native, rows, missing = [], [], [], {}
    start = 0
    for gesture in range(1, N_GESTURES + 1):
        label = NATIVE_CLASS_IDS.index(gesture)  # native 17 -> class 0, others unchanged
        for trial in range(1, N_TRIALS + 1):
            record = folder / f"session{session}_participant{subject}_gesture{gesture}_trial{trial}"
            if not record.with_name(record.name + ".hea").exists():
                missing.setdefault(CLASS_NAMES[label], []).append(trial)
                continue
            x = read_trial(record)  # [28, 10240] at 2048 Hz
            y = resample(x, NATIVE_HZ, rate)  # [28, 5000] at 1000 Hz
            native.append(x)
            pieces.append(y)
            rows.append((label, trial, start, start + y.shape[1]))
            start += y.shape[1]
    labels = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    # Anomalies are checked on the whole session at the native rate: [28, all trials' time steps].
    report = channel_anomalies(np.concatenate(native, axis=1), CHANNEL_NAMES)
    report["missing_repetitions"] = missing
    return np.concatenate(pieces, axis=1), labels, report


def prepare(raw: Path, out: Path, rate: int = 1000, subjects: list[int] | None = None) -> dict:
    """Convert raw GrabMyo into the prepared format in ``out`` (e.g. ``.../grabmyo/prepared/r1000``).

    subjects: ids to prepare (default: every subject found in ``raw``). Subjects already in an existing
    manifest of ``out`` are kept, so subjects can be prepared in batches. Stops before writing anything
    if ``MotionSequence.txt`` disagrees with the expected class order. Anomalies are reported in the
    manifest and printed, never acted on. Returns the manifest.
    """
    check_class_order(raw)
    subjects = subjects or subjects_in(raw)
    out.mkdir(parents=True, exist_ok=True)
    old = read_manifest(out) or {}
    (out / "manifest.json").unlink(missing_ok=True)  # the folder is incomplete until the manifest is rewritten
    anomalies = old.get("anomalies", {})
    done = set(old.get("subjects", []))
    for s in subjects:
        report = {"missing_sessions": [], "sessions": {}}
        for session in SESSIONS:
            folder = raw / f"Session{session}" / f"session{session}_participant{s}"
            if not any(folder.glob("*.hea")):  # no folder, or an empty one
                report["missing_sessions"].append(session)
                continue
            signal, labels, report["sessions"][str(session)] = prepare_session(folder, s, session, rate)
            write_session(out, s, session, signal, labels)
        anomalies[str(s)] = report  # JSON keys are strings
        if report["sessions"]:
            done.add(s)
        print(f"subject {s}: {len(report['sessions'])} sessions prepared")
    manifest = {
        "dataset": NAME,
        "version": VERSION,
        "sampling_rate": rate,
        "native_rate": NATIVE_HZ,
        "class_names": CLASS_NAMES,
        "native_class_ids": NATIVE_CLASS_IDS,
        "channel_names": CHANNEL_NAMES,
        "channel_groups": CHANNEL_GROUPS,
        "label_columns": LABEL_COLUMNS,
        "subjects": sorted(done),
        "anomalies": anomalies,
    }
    write_manifest(out, manifest)
    print_anomalies(anomalies)
    return manifest


def print_anomalies(anomalies: dict) -> None:
    """Print one line per subject/session with something to report (nothing is excluded automatically)."""
    lines = []
    for s, rep in anomalies.items():
        if rep["missing_sessions"]:
            lines.append(f"subject {s}: missing sessions {rep['missing_sessions']}")
        for session, a in rep["sessions"].items():
            found = {k: v for k, v in a.items() if v}  # keep only the non-empty findings
            if found:
                lines.append(f"subject {s} session {session}: {found}")
    print("Anomaly report:" if lines else "Anomaly report: nothing to report")
    for line in lines:
        print("  " + line)


def main(argv=None) -> None:
    """Command line: ``download`` or ``prepare``, see the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m bioadapt.data.grabmyo", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["download", "prepare"])
    parser.add_argument("--subjects", type=int, nargs="+", help="subject ids (default: all)")
    parser.add_argument("--rate", type=int, default=1000, help="prepared sampling rate in Hz (prepare only)")
    parser.add_argument("--data-root", help="default: $DATA_ROOT or <repo>/../datasets")
    args = parser.parse_args(argv)
    root = data_root(args.data_root)
    raw = root / NAME / "raw"
    if args.command == "download":
        download(raw, args.subjects)
    else:
        prepare(raw, prepared_dir(root, NAME, args.rate), args.rate, args.subjects)


if __name__ == "__main__":
    main()
