"""The configuration: ``conf/<dataset>.yaml``, then the network preset ``conf/nets/<net>.yaml``, then the command
line's ``key=value`` overrides. A key the dataset YAML lacks is an error."""
import json
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

CONF_DIR = Path(__file__).parent / "conf"


def load(dataset: str, overrides: list[str]) -> DictConfig:
    cfg = OmegaConf.load(CONF_DIR / f"{dataset}.yaml")
    OmegaConf.set_struct(cfg, True)
    given = OmegaConf.from_dotlist(overrides)
    net = given.net if "net" in given else cfg.net
    return OmegaConf.merge(cfg, OmegaConf.load(CONF_DIR / "nets" / f"{net}.yaml"), given)


def plain(node):
    """An OmegaConf list or dict as a plain Python one."""
    return OmegaConf.to_container(node)


def run_dir(cfg: DictConfig) -> Path:
    """Where the Run of ``cfg`` (one dataset, net, seed and subject) keeps its net and its scores."""
    if cfg.subject is None:
        raise ValueError("a Run needs subject=")
    return Path(cfg.runs_dir) / cfg.dataset.name / cfg.net / f"seed{cfg.seed}" / f"subject{cfg.subject}"


def picks_path(cfg: DictConfig) -> Path:
    """The file of the recalibration's ridge strengths, written by tune and read by score."""
    return CONF_DIR / "picks.json"


def picks(cfg: DictConfig) -> dict:
    """{"ridge": refit ridge strength, "skip": skip-path ridge strength} of the dataset of ``cfg``, for the stages its
    skip path reads (``recalibration.skip.stages``: each was tuned on its own)."""
    return json.loads(picks_path(cfg).read_text())[cfg.dataset.name][cfg.recalibration.skip.stages]
