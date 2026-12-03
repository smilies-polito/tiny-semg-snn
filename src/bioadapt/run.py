"""One Run: train one network for one subject and keep it, or load a kept one.

    load the subject's sessions -> split -> normaliser -> train (best validation epoch) -> validation scores

The Run folder (``config.run_dir``) holds config.yaml, split.json, normaliser.json, model.pt, curves.csv and
scores.json (validation balanced accuracy, accuracy, macro-F1, encoder events per ms).
"""
import json
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from . import protocol
from .config import plain, run_dir
from .data import data_root, load_session, prepared_dir, read_manifest
from .evaluate import Normaliser, predict, scores, to_session
from .model import Net
from .train import calibrate_delta, train, training_runs


def train_run(cfg: DictConfig) -> Path:
    """Train the Run of ``cfg`` and write its folder."""
    device = resolve_device(cfg.device)
    folder = run_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    raw, split, n_classes = load_raw(cfg, int(cfg.subject))
    train_set, validation = split.train, split.validation
    normaliser = Normaliser.fit(raw, train_set, cfg.dataset.recording_per_row)
    sessions = {key: to_session(signal, labels, normaliser, *key) for key, (signal, labels) in raw.items()}
    del raw
    OmegaConf.save(cfg, folder / "config.yaml", resolve=True)
    (folder / "split.json").write_text(json.dumps({"train": train_set, "validation": validation}))
    normaliser.save(folder / "normaliser.json")

    per_row, warm = cfg.dataset.recording_per_row, cfg.warm_ms
    torch.manual_seed(cfg.seed)
    model = new_net(cfg, sessions, n_classes).to(device)

    def validate(net):
        return scores(predict(net, sessions, validation, per_row, warm, device)[0])["balanced_accuracy"]

    curves = train(model, sessions, train_set, validate, n_classes, cfg.training, per_row, cfg.seed, device)
    torch.save(model.state_dict(), folder / "model.pt")
    pd.DataFrame(curves).to_csv(folder / "curves.csv", index=False)
    table, events = predict(model, sessions, validation, per_row, warm, device)
    result = {"validation": {**scores(table), "events_per_ms": events}}
    (folder / "scores.json").write_text(json.dumps(result, indent=2))
    print(f"  {folder}: validation {result['validation']['accuracy']:.1f}", flush=True)
    return folder


def load_run(cli: DictConfig, device) -> tuple[DictConfig, dict, protocol.Split, Net]:
    """The trained net of the Run of ``cli``: (the net's config, the subject's z-scored sessions, the subject's split,
    the net with its send-on-delta step), the net frozen in eval mode."""
    folder, u = run_dir(cli), int(cli.subject)
    cfg = OmegaConf.load(folder / "config.yaml")
    cfg.data_root = cli.data_root  # the data's place on this machine, not on the one that trained the net
    raw, split, n_classes = load_raw(cfg, u)
    stored = json.loads((folder / "split.json").read_text())
    for name, mine in [("train", split.train), ("validation", split.validation)]:
        if {tuple(t) for t in stored[name] if t[0] == u} != {tuple(t) for t in mine}:
            raise ValueError(f"{folder}: subject {u}'s {name} set differs from the one the data gives now")
    normaliser = Normaliser.load(folder / "normaliser.json")
    sessions = {key: to_session(signal, labels, normaliser, *key) for key, (signal, labels) in raw.items()}
    model = new_net(cfg, sessions, n_classes).to(device)
    model.load_state_dict(torch.load(folder / "model.pt", map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    calibrate_delta(model, sessions, training_runs(sessions, split.train, cfg.dataset.recording_per_row),
                    cfg.training.chunk_ms, cfg.training.burn_ms, device)
    return cfg, sessions, split, model


def load_raw(cfg: DictConfig, u: int) -> tuple[dict, protocol.Split, int]:
    """Subject ``u``'s sessions as stored ((subject, session) -> (signal [channel, time], labels)), its split and the
    number of classes."""
    d = cfg.dataset
    folder = prepared_dir(data_root(cfg.data_root), d.name, d.sampling_rate)
    manifest = read_manifest(folder)
    if manifest is None:
        raise FileNotFoundError(f"no prepared data at {folder} (python -m bioadapt.data.{d.name} prepare)")
    if u not in manifest["subjects"]:
        raise ValueError(f"subject={u}: the prepared data has subjects {manifest['subjects']}")
    raw = {(u, s): load_session(folder, u, s, d.channel_group) for s in sessions_of(folder, u)}
    meta = pd.concat([labels.assign(subject=u, session=s)[["subject", "session", "repetition"]]
                      for (_, s), (_, labels) in raw.items()], ignore_index=True)
    split = protocol.build_split(d.protocol, meta, u, plain(d.tuning_subjects))
    return raw, split, len(manifest["class_names"])


def new_net(cfg: DictConfig, sessions: dict, n_classes: int) -> Net:
    n_in = next(iter(sessions.values())).x.shape[1]
    return Net(n_in, n_classes, plain(cfg.dataset.rings), **plain(cfg.network))


def resolve_device(requested: str) -> torch.device:
    """The torch device of ``cfg.device``; a cuda request fails if CUDA is unavailable (never a silent CPU run)."""
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={requested} requested but CUDA is not available")
    return torch.device(requested)


def sessions_of(folder: Path, subject: int) -> list[int]:
    """The session numbers prepared for ``subject``, in order."""
    return sorted(int(p.stem.split("-")[1]) for p in (folder / f"subject-{subject}").glob("session-*.npy"))
