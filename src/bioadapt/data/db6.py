"""Ninapro DB6: download the raw files and convert them to the prepared format.

Run once (from the repo root)::

    python -m bioadapt.data.db6 download [--subjects 1 2] [--data-root DIR]
    python -m bioadapt.data.db6 prepare  [--subjects 1 2] [--rate 1000] [--data-root DIR]

Raw layout: ``raw/S<subject>_D<day>_T<time>.mat``, one MATLAB (v5) file per subject, day (1-5) and time
of day (1 = morning, 2 = afternoon): 10 files per subject. The site serves them as two zip archives per
subject (``_a``: days 1-3, ``_b``: days 4-5); the download extracts the files and deletes the archives.

Inside a file, ``emg`` is ``[time, 16]`` at 2000 Hz (14 electrodes, columns 8 and 9 are empty);
``restimulus`` and ``rerepetition`` are ``[time, 1]``: the label and repetition of every time step
(the "re" versions are the ones refined after the recording to match the real movement).

Prepared output: the same format as GrabMyo (see ``bioadapt.data``). One session = one file, numbered
``(day - 1) * 2 + time`` so session order is recording order. Unlike GrabMyo, a file is one continuous
recording, so its label table is made by cutting the file wherever (label, repetition) changes.
"""
import argparse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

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

NAME = "db6"
VERSION = "Ninapro DB6"
BASE_URL = "https://ninapro.hevs.ch/files/DB6_Preproc/"
NATIVE_HZ = 2000
N_SUBJECTS = 10
DAYS = [1, 2, 3, 4, 5]
TIMES = [1, 2]  # 1 = morning, 2 = afternoon
N_SESSIONS = len(DAYS) * len(TIMES)
N_REPETITIONS = 12  # per grasp per session

# Native label ids found in ``restimulus``, rest first. Read from S1_D1_T1 and reported on S1 and S2 by
# other projects; preparation stops on any id outside this list, so a surprise in a file cannot pass.
NATIVE_CLASS_IDS = [0, 1, 3, 4, 6, 9, 10, 11]
# Class ids are the position in NATIVE_CLASS_IDS: rest 0, then the grasps 1-7 in ascending native id.
# Placeholders: no primary source maps these ids to grasp names yet (the DB6 page lists 7 grasps in a
# figure but does not say which id is which), and a wrong name would reach plots unnoticed.
CLASS_NAMES = ["rest"] + [f"grasp-{i}" for i in NATIVE_CLASS_IDS[1:]]

EMPTY_COLUMNS = [8, 9]  # the two empty emg columns (0-based); checked to be zero, then dropped
KEPT_COLUMNS = [c for c in range(16) if c not in EMPTY_COLUMNS]
CHANNEL_NAMES = [f"E{i}" for i in range(1, 15)]  # 14 electrodes around the forearm, in file order
CHANNEL_GROUPS = {"all": list(range(14))}  # one group: DB6 has a single electrode ring

# Subjects the literature flags (Lin et al., IEEE TNSRE 2023): subject 2 has only two labels on day 2
# morning, subject 9 an all-zero channel on day 1 morning. Both are named in the printed report.
KNOWN_CONCERNS = {2: "only two labels on day 2 morning (Lin 2023)", 9: "an all-zero channel on day 1 morning (Lin 2023)"}


def session_number(day: int, time: int) -> int:
    """Session 1-10 in recording order: day 1 morning = 1, day 1 afternoon = 2, ... day 5 afternoon = 10."""
    return (day - 1) * 2 + time


def file_name(subject: int, day: int, time: int) -> str:
    """Raw file name, e.g. ``S1_D1_T1.mat``."""
    return f"S{subject}_D{day}_T{time}.mat"


# ---- Download ------------------------------------------------------------------------------------

def missing_files(raw: Path, subject: int) -> list[str]:
    """Names of the subject's 10 session files that are not (yet) in ``raw``."""
    return [file_name(subject, d, t) for d in DAYS for t in TIMES if not (raw / file_name(subject, d, t)).exists()]


def check_download(raw: Path, subjects: list[int]) -> None:
    """Raise listing every missing session file (10 per subject)."""
    problems = [f"subject {s}: {name} missing" for s in subjects for name in missing_files(raw, s)]
    if problems:
        raise RuntimeError("DB6 download incomplete:\n  " + "\n  ".join(problems))


def fetch_subject(raw: Path, subject: int) -> None:
    """Download and extract one subject's two archives, then delete them. Does nothing if all 10 files exist.

    The site publishes no checksums, so each archive is checked with ``zipfile.testzip`` (every member's
    CRC) before anything is extracted. Only the subject's 10 session files are extracted, flat into ``raw``, each to a
    ``.part`` file renamed when complete, so a file at its final name is whole. An interrupted archive
    download resumes (see ``fetch``); a corrupt archive is deleted and the command asks to run again.
    """
    for suffix in ("a", "b"):
        if not missing_files(raw, subject):
            return
        zpath = raw / f"DB6_s{subject}_{suffix}.zip"
        fetch(f"{BASE_URL}DB6_s{subject}_{suffix}.zip", zpath, sha256=None)
        try:
            z = zipfile.ZipFile(zpath)
        except zipfile.BadZipFile:  # truncated, or an error page served with HTTP 200
            zpath.unlink()
            raise RuntimeError(f"{zpath.name} is not a valid zip; it was deleted, run the download again") from None
        with z:
            bad = z.testzip()  # name of the first member with a bad CRC, or None
            if bad:
                zpath.unlink()
                raise RuntimeError(f"{zpath.name}: corrupt member {bad}; the archive was deleted, run the download again")
            wanted = {file_name(subject, d, t) for d in DAYS for t in TIMES}
            for member in z.namelist():
                name = Path(member).name  # drop any folder inside the archive
                if name in wanted:  # ignores junk entries such as macOS ``__MACOSX/._*`` files
                    dest = raw / name
                    part = dest.with_name(dest.name + ".part")
                    with z.open(member) as src, open(part, "wb") as out:
                        out.write(src.read())  # one file is ~100 MB, fine in memory
                    part.replace(dest)
        zpath.unlink()  # the extracted files are the raw data; keeping the zips would double the disk use


def download(raw: Path, subjects: list[int] | None = None, workers: int = 4) -> None:
    """Fetch DB6 (all 10 subjects, or only ``subjects``) into ``raw``, then check 10 files per subject.

    Subjects already complete are skipped without any network request, so a repeated download does nothing.
    """
    raw.mkdir(parents=True, exist_ok=True)
    subjects = subjects or list(range(1, N_SUBJECTS + 1))
    todo = [s for s in subjects if missing_files(raw, s)]
    print(f"DB6: {len(subjects)} subjects wanted, {len(subjects) - len(todo)} already complete, {len(todo)} to fetch")
    with ThreadPoolExecutor(workers) as pool:
        for s, _ in zip(todo, pool.map(lambda s: fetch_subject(raw, s), todo)):
            print(f"  subject {s} fetched")
    check_download(raw, subjects)
    print("DB6: download complete and checked")


# ---- Prepare -------------------------------------------------------------------------------------

def label_rows(labels: np.ndarray, repetitions: np.ndarray) -> pd.DataFrame:
    """Cut a continuous file into label-table rows: one per run of constant (label, repetition).

    labels, repetitions: int [time] at the native rate (native label ids already turned into class ids).
    Returns a table with columns label, repetition, start, end at the native rate (``end`` exclusive).
    A rest belongs to the repetition that follows it, so only the final rest has repetition 0 in the file:
    it is given the last repetition. Repetition 0 anywhere else stops preparation.
    """
    # A new row starts wherever either value differs from the previous time step.
    change = np.flatnonzero((np.diff(labels) != 0) | (np.diff(repetitions) != 0)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(labels)]])
    rows = pd.DataFrame({"label": labels[starts], "repetition": repetitions[starts], "start": starts, "end": ends})
    zero = rows.repetition == 0
    if zero.any():
        if not (zero.sum() == 1 and zero.iloc[-1] and rows.label.iloc[-1] == 0):
            raise ValueError(f"repetition 0 found outside the trailing rest: rows {rows.index[zero].tolist()}")
        rows.loc[rows.index[-1], "repetition"] = rows.repetition.max()
    return rows


def read_session(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one raw file. Returns (emg float32 [14, time], class ids int [time], repetitions int [time]), native rate.

    Stops if the two dropped columns are not empty, or if ``restimulus`` holds an id outside
    ``NATIVE_CLASS_IDS``. A file with only some of the expected ids is accepted (the report notes it).
    """
    m = loadmat(path)  # MATLAB v5 file -> dict of numpy arrays
    emg = m["emg"]  # [time, 16]
    if np.any(emg[:, EMPTY_COLUMNS] != 0):
        raise ValueError(f"{path.name}: emg columns {EMPTY_COLUMNS} are expected to be empty but are not; preparation stopped")
    native = m["restimulus"].ravel()
    unexpected = sorted(set(np.unique(native).tolist()) - set(NATIVE_CLASS_IDS))
    if unexpected:
        raise ValueError(
            f"{path.name}: restimulus has ids {unexpected} outside the expected {NATIVE_CLASS_IDS}; preparation stopped"
        )
    # Native id -> class id by position in NATIVE_CLASS_IDS. ``searchsorted`` works because that list is ascending.
    classes = np.searchsorted(NATIVE_CLASS_IDS, native)
    return emg[:, KEPT_COLUMNS].T.astype(np.float32), classes, m["rerepetition"].ravel().astype(int)


def prepare_session(path: Path, rate: int):
    """Convert one raw file. Returns (signal float32 [14, time] at ``rate``, label table, anomaly dict)."""
    x, classes, reps = read_session(path)  # [14, n] at 2000 Hz
    rows = label_rows(classes, reps)
    y = resample(x, NATIVE_HZ, rate)  # [14, n * rate / 2000]
    # Row boundaries move with the signal; the last one is the resampled length so the rows still tile it.
    bounds = np.round(rows.start.to_numpy() * rate / NATIVE_HZ).astype(int)
    rows["start"] = bounds
    rows["end"] = np.append(bounds[1:], y.shape[1])
    report = channel_anomalies(x, CHANNEL_NAMES)  # on the native-rate signal, as for GrabMyo
    present = set(classes.tolist())
    report["missing_classes"] = [CLASS_NAMES[c] for c in range(len(CLASS_NAMES)) if c not in present]
    per_class = rows[rows.label > 0].groupby("label").repetition.nunique()
    report["incomplete_repetitions"] = {
        CLASS_NAMES[c]: int(per_class.get(c, 0)) for c in sorted(present - {0}) if per_class.get(c, 0) != N_REPETITIONS
    }
    return y, rows, report


def subjects_in(raw: Path) -> list[int]:
    """Subject ids with at least one session file in ``raw``."""
    return sorted({int(p.name.split("_")[0][1:]) for p in raw.glob("S*_D*_T*.mat")})


def prepare(raw: Path, out: Path, rate: int = 1000, subjects: list[int] | None = None) -> dict:
    """Convert raw DB6 into the prepared format in ``out`` (e.g. ``.../db6/prepared/r1000``).

    subjects: ids to prepare (default: every subject found in ``raw``). Subjects already in an existing
    manifest of ``out`` are kept, so subjects can be prepared in batches. A file with an unexpected label
    id or non-empty dropped columns stops preparation. Anomalies are reported in the manifest and
    printed, never acted on. Returns the manifest.
    """
    subjects = subjects or subjects_in(raw)
    out.mkdir(parents=True, exist_ok=True)
    old = read_manifest(out) or {}
    (out / "manifest.json").unlink(missing_ok=True)  # the folder is incomplete until the manifest is rewritten
    anomalies = old.get("anomalies", {})
    done = set(old.get("subjects", []))
    for s in subjects:
        report = {"missing_sessions": [], "sessions": {}}
        for day in DAYS:
            for time in TIMES:
                session = session_number(day, time)
                path = raw / file_name(s, day, time)
                if not path.exists():
                    report["missing_sessions"].append(session)
                    continue
                signal, labels, report["sessions"][str(session)] = prepare_session(path, rate)
                write_session(out, s, session, signal, labels)
        anomalies[str(s)] = report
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
    """Print one line per subject/session with something to report."""
    lines = []
    for s, rep in anomalies.items():
        if rep["missing_sessions"]:
            lines.append(f"subject {s}: missing sessions {rep['missing_sessions']}")
        found_any = bool(rep["missing_sessions"])
        for session, a in rep["sessions"].items():
            found = {k: v for k, v in a.items() if v}
            if found:
                found_any = True
                lines.append(f"subject {s} session {session}: {found}")
        if int(s) in KNOWN_CONCERNS and not found_any:
            lines.append(f"subject {s}: checked, nothing found (literature: {KNOWN_CONCERNS[int(s)]})")
    print("Anomaly report:" if lines else "Anomaly report: nothing to report")
    for line in lines:
        print("  " + line)


def main(argv=None) -> None:
    """Command line: ``download`` or ``prepare``, see the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m bioadapt.data.db6", description=__doc__.splitlines()[0])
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
