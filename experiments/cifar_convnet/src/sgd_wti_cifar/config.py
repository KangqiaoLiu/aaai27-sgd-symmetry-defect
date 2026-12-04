from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

from . import VERSION


@dataclass
class CommonConfig:
    c1: int = 16
    c2: int = 32
    n_class: int = 10
    train_size: int = 4096
    batch_size: int = 64
    lr: float = 0.1
    steps: int = 600
    init_scales: tuple = (0.15, 0.10, 0.20)
    divergence_threshold: float = 1.0e8
    tag: str = ""


@dataclass
class BridgeConfig(CommonConfig):
    ensemble: int = 8


@dataclass
class ControlConfig(CommonConfig):
    ensemble: int = 12
    alpha: float = 1.0
    beta: float = 0.9
    eps: float = 1.0e-8
    control_clip: float = 5.0


def build_preset(name: str = "paper") -> Dict[str, Any]:
    if name != "paper":
        raise ValueError(f"Unknown preset: {name}")
    return {
        "version": VERSION,
        "dataset": "cifar10",
        "bridge": asdict(BridgeConfig()),
        "control": asdict(ControlConfig()),
        "run": {"show_progress": True},
    }


def output_root(project_root: Path) -> Path:
    return project_root / "outputs"


def dataset_cache_root(project_root: Path) -> Path:
    return project_root.parents[1] / "data_cache" / "cifar10"
