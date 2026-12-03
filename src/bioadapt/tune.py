"""Choose the recalibration's ridge strengths on the tuning sessions only (DB6 session 6, GrabMyo's Tuning Subjects):
the pair (refit ridge, skip ridge) of the grid with the best mean accuracy of the network "ours" recalibrated with
k = tune_k repetitions, per subject first, then over subjects. It reads the rows score.py wrote and rewrites the
dataset's entry of conf/picks.json for ``recalibration.skip.stages``; rerun score afterwards if the pick changed.
``runs_dir`` and ``recalibration.name`` select which scores it reads.
"""
import json
import statistics as st
from collections import defaultdict

from omegaconf import DictConfig, OmegaConf

from .config import picks_path, run_dir
from .score import scores_name


def tune(cfg: DictConfig) -> dict:
    rec = cfg.recalibration
    acc = defaultdict(lambda: defaultdict(list))  # (ridge, skip ridge) -> subject -> accuracies
    for subject in range(1, cfg.dataset.n_subjects + 1):
        run = run_dir(OmegaConf.merge(cfg, {"subject": subject, "net": "ours"}))
        path = run / scores_name("recal", rec.name, "json")
        if not path.exists():
            continue
        for r in json.loads(path.read_text())["rows"]:
            if r["role"] == "tune" and r["k"] == rec.tune_k and r["part"] == "both":
                acc[(r["ridge"], r["skip_ridge"])][subject].append(r["accuracy"])
    grid = {(r, v) for r in rec.tune_ridge for v in rec.tune_skip}
    if not acc or set(acc) != grid:
        raise ValueError(f"no complete tuning grid in the scored Runs of {cfg.dataset.name} (score them first)")
    mean = {pair: st.mean(st.mean(a) for a in by.values()) for pair, by in acc.items()}
    for (ridge, skip), m in sorted(mean.items()):
        print(f"  ridge {ridge:<5} skip {skip:<5} {m:.2f}  ({len(acc[(ridge, skip)])} subjects)")
    ridge, skip = max(mean, key=mean.get)
    path = picks_path(cfg)
    picks, stages = json.loads(path.read_text()), rec.skip.stages
    picks[cfg.dataset.name][stages] = {"ridge": ridge, "skip": skip}
    path.write_text(json.dumps(picks, indent=2) + "\n")
    print(f"{cfg.dataset.name}, skip path on {stages} stages: ridge {ridge}, skip {skip} -> {path}")
    return picks[cfg.dataset.name][stages]
