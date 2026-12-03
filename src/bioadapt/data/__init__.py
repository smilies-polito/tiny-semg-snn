"""Where the data is and how a dataset is stored: shared by the dataset modules and the Run.

Three layers per dataset, under ``<data_root>/<dataset>/``:

    raw/              files exactly as downloaded, never modified
    prepared/r<rate>/ manifest.json                      written last: its presence marks the folder complete
                      subject-<s>/session-<n>.npy         continuous signal, float32 [channel, time]
                      subject-<s>/session-<n>.labels.csv  one row per gesture or rest: label, repetition, start, end

``start`` and ``end`` are time-step indices at the prepared rate, ``end`` exclusive, so a row covers
``signal[:, start:end]``.
"""
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = REPO_ROOT.parent / "datasets"
LABEL_COLUMNS = ["label", "repetition", "start", "end"]

# Anomaly thresholds (report only, nothing is excluded automatically).
FLAT_RATIO = 1e-3  # flat: a channel's std below this fraction of the session's median channel std
SATURATION_FRACTION = 1e-3  # saturated: more than 0.1 % of time steps sit exactly at the channel's min or max


def data_root(path=None) -> Path:
    """The folder holding every dataset: ``path`` if given, else ``$DATA_ROOT``, else ``../datasets``."""
    return Path(path or os.environ.get("DATA_ROOT") or DEFAULT_DATA_ROOT).expanduser()


def prepared_dir(root, dataset: str, rate: int) -> Path:
    """Prepared folder of one dataset at one sampling rate, e.g. ``<root>/grabmyo/prepared/r1000``."""
    return Path(root) / dataset / "prepared" / f"r{rate}"


def read_manifest(folder: Path) -> dict | None:
    """The manifest of a prepared folder, or None if the folder is not (yet) complete."""
    path = folder / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_session(prepared: Path, subject: int, session: int, channel_group: str):
    """Load one session as the continuous signal and its label table.

    prepared: the ``.../prepared/r<rate>`` folder; channel_group: a key of the manifest's ``channel_groups``.
    Returns ``(signal, labels)``: float32 ``[channel, time]`` (the group's channels in manifest order) and the
    label table, one row per gesture or rest with columns label, repetition, start, end.
    """
    prepared = Path(prepared)
    manifest = read_manifest(prepared)
    if manifest is None:
        raise FileNotFoundError(f"no complete prepared folder at {prepared} (run the dataset's prepare command)")
    npy = prepared / f"subject-{subject}" / f"session-{session}.npy"
    signal = np.load(npy, mmap_mode="r")[manifest["channel_groups"][channel_group]]
    return np.ascontiguousarray(signal), pd.read_csv(npy.with_suffix(".labels.csv"))


# ---- Preparation helpers shared by the dataset modules ---------------------------------------------

def resample(signal: np.ndarray, native_hz: int, target_hz: int) -> np.ndarray:
    """Change the sampling rate of a continuous signal with a polyphase, anti-aliasing filter.

    signal: [channel, time] at ``native_hz``. Returns float32 [channel, time * target_hz / native_hz]
    (rounded up). Equal rates return the signal unchanged (as float32).
    """
    if native_hz == target_hz:
        return signal.astype(np.float32)
    g = gcd(native_hz, target_hz)
    return resample_poly(signal, target_hz // g, native_hz // g, axis=1).astype(np.float32)


def channel_anomalies(signal: np.ndarray, channel_names: list[str]) -> dict:
    """Flat and saturated channels of one session, reported by name.

    signal: [channel, time], the whole session at the native rate (resampling would smooth away the
    plateaus a saturated channel shows). Returns ``{"flat": [names], "saturated": [names]}``.
    """
    std = signal.std(axis=1)
    flat = std <= FLAT_RATIO * np.median(std)
    # A healthy channel hits its max and min once or twice; a clipped one sits there for whole stretches.
    at_max = (signal == signal.max(axis=1, keepdims=True)).mean(axis=1)
    at_min = (signal == signal.min(axis=1, keepdims=True)).mean(axis=1)
    saturated = ~flat & (at_max + at_min > SATURATION_FRACTION)  # a flat channel is "at its max" everywhere
    return {
        "flat": [n for n, f in zip(channel_names, flat) if f],
        "saturated": [n for n, s in zip(channel_names, saturated) if s],
    }


def write_session(folder: Path, subject: int, session: int, signal: np.ndarray, labels: pd.DataFrame) -> None:
    """Save one session in the prepared format (``subject-<s>/session-<n>.npy`` and ``.labels.csv``)."""
    d = folder / f"subject-{subject}"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"session-{session}.npy", signal.astype(np.float32))
    labels[LABEL_COLUMNS].to_csv(d / f"session-{session}.labels.csv", index=False)


def write_manifest(folder: Path, manifest: dict) -> None:
    """Write ``manifest.json`` last, atomically: a half-written manifest can never look complete."""
    tmp = folder / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(folder / "manifest.json")


def sha256_of(path: Path) -> str:
    """SHA-256 of a file as a hex string, read in 1 MB pieces so a large file never sits in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, sha256: str | None, attempts: int = 3) -> None:
    """Download one file to ``dest``, resuming a previous partial download, and check its checksum.

    Bytes go to ``<dest>.part``; only a complete (and, with ``sha256``, verified) file is renamed to
    ``dest``. So a file at its final path is always complete, and an interrupted one resumes where it stopped.
    """
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
                mode = "ab" if resp.status == 206 else "wb"  # 206 = server honoured the range; 200 = whole file
                with open(part, mode) as f:
                    shutil.copyfileobj(resp, f)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:  # "range not satisfiable": the .part file is already complete
                break
            if attempt == attempts:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts:
                raise
        time.sleep(2 * attempt)
    if sha256 is not None and sha256_of(part) != sha256:
        part.unlink()
        raise RuntimeError(f"checksum mismatch for {url}; the partial file was deleted, run the download again")
    part.replace(dest)
