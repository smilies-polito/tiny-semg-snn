"""Score one trained Run on every target session: without recalibration, and for every k with the one-read
recalibration (recalibrate.py). Writes into the Run folder:

    recal.json           one row per session, k and part: none; refit (W alone); both (W and the skip path V, the
                         paper's), with the ridge strengths of conf/picks.json for the stages the skip path reads
                         (``recalibration.skip.stages``). On the tune sessions at k = tune_k,
                         also both for every ridge pair of recalibration.tune_ridge x tune_skip (read by tune.py).
    predictions.parquet  every decision without recalibration and with it (both, k = tune_k)

With ``recalibration.name`` set, the two files are recal-<name>.json and predictions-<name>.parquet, so an ablation
of the skip path does not overwrite the paper's scores.
"""
import json
import time
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from .config import picks, run_dir
from .evaluate import scores
from .recalibrate import (
    Skip,
    declared_counts,
    fit,
    membranes,
    read,
    run_calibration,
    run_evaluation,
    scored,
    shared_readout,
    skip_scores,
    source_floors,
)
from .run import load_run, resolve_device


def score_run(cli: DictConfig) -> Path:
    folder = run_dir(cli)
    tic = time.perf_counter()
    cfg, sessions, split, net = load_run(cli, resolve_device(cli.device))
    rec, ks = cli.recalibration, list(cli.dataset.protocol.ks)
    per_row, burn, warm = cfg.dataset.recording_per_row, cfg.training.burn_ms, cfg.warm_ms
    chosen = picks(cli)
    skip = Skip(**rec.skip)
    n_classes = net.readout.fc.out_features
    sources = [(int(cli.subject), s) for s in cfg.dataset.protocol.source_sessions]
    shared = shared_readout(net)
    floors = source_floors(net, sessions, sources, ks, per_row, burn, skip, rec.floor) if skip.floored else None
    rows, tables = [], []

    def add(target, k, part, table, **fields):
        s = scores(table)
        rows.append({"session": target.session, "role": target.role, "k": k, "part": part, **fields,
                     "accuracy": s["accuracy"], "balanced_accuracy": s["balanced_accuracy"],
                     "macro_f1": s["macro_f1"]})
        return table

    for target in split.target_sessions:
        key = (target.subject, target.session)
        evaluation = run_evaluation(net, {key: sessions[key]}, target.evaluation, per_row, warm, [skip])
        calibration = run_calibration(net, shared, sessions[key], target.calibration(max(ks)), per_row, burn, [skip])
        frozen = add(target, 0, "none", scored(evaluation, membranes(evaluation, net.readout)))
        tables.append(frozen.assign(k=0, part="none"))
        for k in ks:
            reps = [r for _, _, r in target.calibration(k)]
            r = read(calibration, reps, skip, None if floors is None else floors[k],
                     declared_counts(sessions, sources, reps, per_row, n_classes))
            pairs = [(chosen["ridge"], chosen["skip"])]
            if target.role == "tune" and k == rec.tune_k:
                pairs += [(a, b) for a in rec.tune_ridge for b in rec.tune_skip if (a, b) != pairs[0]]
            membrane = {}  # W does not depend on the skip path: one membrane per ridge strength
            for ridge, skip_ridge in pairs:
                both = fit(r, shared, ridge, skip_ridge)
                if ridge not in membrane:
                    membrane[ridge] = membranes(evaluation, both.readout)
                    add(target, k, "refit", scored(evaluation, membrane[ridge]), ridge=ridge)
                table = add(target, k, "both", scored(evaluation, membrane[ridge], skip_scores(evaluation, both, skip)),
                            ridge=ridge, skip_ridge=skip_ridge, skip_inputs=len(both.kept), read_state=r.state(),
                            skip_events_per_ms=calibration.events_per_ms[skip])
                if k == rec.tune_k and (ridge, skip_ridge) == pairs[0]:
                    tables.append(table.assign(k=k, part="both"))
        print(f"  {folder} session {target.session} ({target.role}): " + "  ".join(
            f"k{r['k']} {r['part']} {r['accuracy']:.1f}" for r in rows if r["session"] == target.session
            and r.get("ridge") in (None, chosen["ridge"]) and r.get("skip_ridge") in (None, chosen["skip"])),
            flush=True)
    (folder / scores_name("recal", rec.name, "json")).write_text(json.dumps(
        {"picks": chosen, "skip": dict(rec.skip), "seconds": time.perf_counter() - tic, "rows": rows}, indent=1))
    pd.concat(tables, ignore_index=True).to_parquet(folder / scores_name("predictions", rec.name, "parquet"),
                                                     index=False)
    return folder


def scores_name(stem: str, name: str | None, suffix: str) -> str:
    """recal.json / predictions.parquet, or recal-<name>.json etc. with ``recalibration.name``."""
    return f"{stem}.{suffix}" if name is None else f"{stem}-{name}.{suffix}"
