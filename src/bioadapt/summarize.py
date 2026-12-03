"""The paper's numbers from the scored Runs of one dataset: ``python -m bioadapt summarize <dataset>``.

Accuracy is plain accuracy over every 10 ms decision of the reported sessions (DB6 sessions 7-10, GrabMyo days 8 and
29 of the subjects that are not Tuning Subjects), averaged per subject over its sessions and its seeds, then over
subjects. A difference between two methods is the mean +- standard error over subjects, the subjects where it is
positive / all, and the two-sided Wilcoxon signed-rank p on the paired per-subject accuracies; two networks are paired
on the seeds both have.

It prints, for every scored network (``<runs_dir>/<dataset>/<net>/``) and every recalibration it was scored with
(recal.json, recal-<name>.json):
    parameters after recalibration, encoder events per ms and validation accuracy (the training days, held out)
    accuracy without recalibration (none), with the readout refit alone (refit) and with ours (both), at every k
    the skip path's events per ms and the values the read holds while calibrating, at k = tune_k
then the LDA retrained at every k, ours against the LDA and against the refit alone at every k, every other network
or recalibration against ours, ours per session, ours per class before and after recalibration, and on DB6 ours over
sessions 6-10 (the comparison with published results, which score every later session).
"""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from scipy.stats import wilcoxon

REFERENCE = ("ours", None)  # (net, recalibration name): the paper's network and recalibration


def summarize(cfg: DictConfig) -> None:
    root, ks, tune_k = Path(cfg.runs_dir) / cfg.dataset.name, list(cfg.dataset.protocol.ks), cfg.recalibration.tune_k
    scored = scored_runs(root)
    if REFERENCE not in scored:
        raise FileNotFoundError(f"no scored Run of ours in {root} (train and score first)")
    lda = lda_accuracy(root)

    print(f"# {cfg.dataset.name}: mean over sessions and seeds per subject, then over subjects\n")
    for (net, name), files in scored.items():
        print(f"## {net}, recalibration {name or 'default'} ({len(files)} Runs, seeds {seeds_of(files)})")
        print(describe(net, files, ks, tune_k))
    if lda:
        print("## LDA retrained\n" + "  ".join(f"k{k} {mean(lda[k]):.1f}" for k in ks) + "\n")

    ours = scored[REFERENCE]
    print("## ours against the LDA and against the readout refit alone")
    for k in ks:
        both = accuracy(ours, "both", k)
        print(f"k{k}  ours - LDA {diff(both, lda.get(k, {}))}   ours - refit {diff(both, accuracy(ours, 'refit', k))}")
    print(f"\n## against ours (k = {tune_k})")
    for key, files in scored.items():
        if key != REFERENCE:
            print(f"{key[0]}, recalibration {key[1] or 'default'} - ours: "
                  f"{diff(accuracy(files, 'both', tune_k), accuracy(ours, 'both', tune_k))}")
    print(f"\n## ours per session (k = {tune_k})")
    for session, by_part in per_session(ours, tune_k).items():
        print(f"session {session}: " + "  ".join(f"{part} {a:.1f}" for part, a in by_part.items()))
    print(f"\n## ours per class, k = {tune_k} (every decision of the reported sessions, class: before -> after)")
    print("  ".join(f"{c}: {before:.0f} -> {after:.0f}" for c, (before, after) in per_class(ours).items()))
    if cfg.dataset.name == "db6":
        roles = ("report", "tune")
        print(f"\n## DB6 sessions 6-10 (k = {tune_k}): none {mean(accuracy(ours, 'none', 0, roles)):.1f}, "
              f"ours {mean(accuracy(ours, 'both', tune_k, roles)):.1f}, "
              f"LDA {mean(lda_accuracy(root, roles).get(tune_k, {})):.1f}")


def scored_runs(root: Path) -> dict:
    """{(net, recalibration name or None): [recal file of every scored Run]}, ours first."""
    found = defaultdict(list)
    for path in sorted(root.glob("*/seed*/subject*/recal*.json")):
        name = path.stem[len("recal-"):] if path.stem.startswith("recal-") else None
        found[(path.parents[2].name, name)].append(path)
    return dict(sorted(found.items(), key=lambda item: (item[0] != REFERENCE, item[0][0], item[0][1] or "")))


def describe(net: str, files: list[Path], ks: list[int], tune_k: int) -> str:
    """The lines of one (network, recalibration) of the module docstring."""
    folders = [f.parent for f in files]
    validation = per_subject([(f, json.loads((f / "scores.json").read_text())["validation"]) for f in folders
                              if reported(f)])
    skip = json.loads(files[0].read_text())["skip"]
    state = max(r["read_state"] for f in files for r in rows(f) if r["part"] == "both" and r["k"] == tune_k)
    events, undefined = None, 0
    if not skip["analogue"]:
        # A stage with a negative trained gain has no log level (NaN): the fit leaves it out, but its Run's event
        # count is undefined, so such Runs are left out of the mean and counted.
        counts = accuracy(files, "both", tune_k, key="skip_events_per_ms")
        undefined = sum(np.isnan(v) for by in counts.values() for v in by.values())
        events = mean({s: kept for s, by in counts.items() if (kept := {x: v for x, v in by.items() if not np.isnan(v)})})
    lines = [(f"params {params(folders[0], skip['stages'])}, encoder events/ms "
             f"{mean(validation['events_per_ms']):.1f}, validation {mean(validation['accuracy']):.1f}"),
             f"none {mean(accuracy(files, 'none', 0)):.1f}  "
             + "  ".join(f"k{k} refit {mean(accuracy(files, 'refit', k)):.1f} both {mean(accuracy(files, 'both', k)):.1f}"
                         for k in ks),
             f"skip path {skip}: " + ("no events" if events is None else f"events/ms {events:.2f}")
             + (f" ({undefined} Runs with an undefined count left out)" if undefined else ""),
             f"the read holds {state} values ({4 * state / 1024:.1f} KiB in float32)"]
    return "\n".join(lines) + "\n"


def rows(path: Path, roles=("report",)) -> list[dict]:
    """The rows of one recal file in the sessions of ``roles``, with the ridge strengths it was scored with."""
    stored = json.loads(path.read_text())
    chosen = stored["picks"]
    return [r for r in stored["rows"] if r["role"] in roles and r.get("ridge") in (None, chosen["ridge"])
            and r.get("skip_ridge") in (None, chosen["skip"])]


def accuracy(files: list[Path], part: str, k: int, roles=("report",), key: str = "accuracy") -> dict:
    """{subject: {seed: accuracy}} (or another field ``key`` of the rows) of one part at one k, the mean over the
    subject's sessions."""
    got = defaultdict(lambda: defaultdict(list))
    for path in files:
        subject, seed = run_of(path.parent)
        for r in rows(path, roles):
            if r["part"] == part and r["k"] == k:
                got[subject][seed].append(r[key])
    return {s: {seed: st.mean(a) for seed, a in by.items()} for s, by in got.items()}


def per_subject(values: list[tuple[Path, dict]]) -> dict:
    """{key: {subject: {seed: value}}} of the dicts of every Run folder."""
    out = defaultdict(lambda: defaultdict(dict))
    for folder, d in values:
        subject, seed = run_of(folder)
        for key, v in d.items():
            out[key][subject][seed] = v
    return out


def reported(folder: Path) -> bool:
    """The Run's subject has reported sessions (GrabMyo's Tuning Subjects have none)."""
    return any(r["role"] == "report" for r in json.loads(next(folder.glob("recal*.json")).read_text())["rows"])


def lda_accuracy(root: Path, roles=("report",)) -> dict:
    """{k: {subject: {None: accuracy}}}: the LDA has no seed."""
    got = defaultdict(lambda: defaultdict(list))
    for path in sorted((root / "lda").glob("subject*.json")):
        for r in json.loads(path.read_text()):
            if r["role"] in roles:
                got[r["k"]][int(path.stem[len("subject"):])].append(r["accuracy"])
    return {k: {s: {None: st.mean(a)} for s, a in by.items()} for k, by in got.items()}


def per_session(files: list[Path], k: int) -> dict:
    """{session: {part: mean over subjects}} of none, refit and both at k (each subject's seeds averaged first)."""
    got = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in files:
        subject, _ = run_of(path.parent)
        for r in rows(path):
            if (r["part"], r["k"]) in (("none", 0), ("refit", k), ("both", k)):
                got[r["session"]][r["part"]][subject].append(r["accuracy"])
    return {session: {part: st.mean(st.mean(a) for a in by.values()) for part, by in sorted(parts.items(),
                      key=lambda item: ("none", "refit", "both").index(item[0]))}
            for session, parts in sorted(got.items())}


def per_class(files: list[Path]) -> dict:
    """{class: (% right before, % right after)} over every decision of the reported sessions of every Run
    (predictions.parquet holds none and both at k = tune_k)."""
    right = defaultdict(lambda: np.zeros(2))
    total = defaultdict(lambda: np.zeros(2))
    for path in files:
        table = pd.read_parquet(path.parent / path.name.replace("recal", "predictions").replace(".json", ".parquet"))
        reported_sessions = {r["session"] for r in rows(path)}
        table = table[table.session.isin(reported_sessions)]
        for i, part in enumerate(("none", "both")):
            t = table[table.part == part]
            for c, group in t.groupby("label"):
                right[c][i] += (group.pred == c).sum()
                total[c][i] += len(group)
    return {int(c): tuple(100 * right[c] / total[c]) for c in sorted(total)}


def params(folder: Path, skip_stages: str) -> int:
    """Parameters after recalibration: two per resonator band, a gain, an offset and a time constant per encoder stage,
    the hidden layer, the refitted readout C (H + 1) and its one shared time constant, and at most C (M' + 1) skip
    weights on the M' stages the skip path reads."""
    sd = torch.load(folder / "model.pt", map_location="cpu")
    n_classes, hidden = sd["readout.fc.weight"].shape
    stages = sd["gain"].numel()
    read = stages if skip_stages == "all" else sd["gain"].shape[0]
    return (2 * sd["log_band_freq"].numel() + 3 * stages + sd["fc.weight"].numel() + sd["fc.bias"].numel()
            + n_classes * (hidden + 1) + 1 + n_classes * (read + 1))


def diff(a: dict, b: dict) -> str:
    """a - b over the subjects both have ({subject: {seed: accuracy}}; the seeds both have, unless one has none)."""
    d = []
    for s in sorted(set(a) & set(b)):
        seeds = set(a[s]) & set(b[s])
        if None in a[s] or None in b[s]:
            d.append(st.mean(a[s].values()) - st.mean(b[s].values()))
        elif seeds:
            d.append(st.mean(a[s][x] for x in seeds) - st.mean(b[s][x] for x in seeds))
    d = np.array(d)
    if len(d) < 2:
        return "fewer than two paired subjects"
    p = wilcoxon(d).pvalue if np.any(d) else 1.0
    return f"{d.mean():+.2f} +- {d.std(ddof=1) / len(d) ** 0.5:.2f}, {(d > 0).sum()}/{len(d)}, p {p:.2g}"


def mean(by_subject: dict) -> float:
    """The mean over subjects of each subject's mean over seeds ({subject: {seed: value}})."""
    return st.mean(st.mean(v.values()) for v in by_subject.values()) if by_subject else float("nan")


def run_of(folder: Path) -> tuple[int, int]:
    """(subject, seed) of a Run folder <net>/seed<seed>/subject<subject>."""
    return int(folder.name[len("subject"):]), int(folder.parent.name[len("seed"):])


def seeds_of(files: list[Path]) -> str:
    return ",".join(str(s) for s in sorted({run_of(f.parent)[1] for f in files}))
