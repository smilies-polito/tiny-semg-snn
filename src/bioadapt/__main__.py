"""``python -m bioadapt <command> <dataset> [key=value ...]``

    train   train networks (run.py); a Run whose model.pt exists is skipped
    score   recalibrate and score trained networks on every target session (score.py)
    tune    choose the recalibration's ridge strengths from the tuning sessions' scores (tune.py)
    lda     the LDA baseline retrained on each calibration (lda.py)
    summarize  the paper's numbers from every scored Run of the dataset (summarize.py)

train and score run the network ``net=`` (default ours, presets in conf/nets/) for one subject with ``subject=``, and
for every subject of the dataset without it, one after the other. Keys as in conf/<dataset>.yaml.
"""
import sys

from . import lda, score, summarize, tune
from .config import load, run_dir
from .run import train_run


def main(command: str, dataset: str, overrides: list[str]):
    if command == "tune":
        return tune.tune(load(dataset, overrides))
    if command == "lda":
        return lda.lda(load(dataset, overrides))
    if command == "summarize":
        return summarize.summarize(load(dataset, overrides))
    if command not in ("train", "score"):
        raise SystemExit(f"unknown command {command!r}: train, score, tune, lda or summarize")
    base = load(dataset, overrides)
    subjects = [base.subject] if base.subject is not None else range(1, base.dataset.n_subjects + 1)
    for subject in subjects:
        cfg = load(dataset, [*overrides, f"subject={subject}"])
        if command == "train":
            train_once(cfg)
        else:
            score.score_run(cfg)


def train_once(cfg):
    """Train the Run of ``cfg`` unless its model.pt exists."""
    if (run_dir(cfg) / "model.pt").exists():
        print(f"{run_dir(cfg)}: trained, skipped", flush=True)
        return
    train_run(cfg)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
