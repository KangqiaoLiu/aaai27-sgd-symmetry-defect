from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

from . import VERSION


@dataclass
class CommonConfig:
    dim: int = 784
    hidden: int = 128
    n_class: int = 10
    train_size: int = 8192
    batch_size: int = 64
    lr: float = 0.05
    steps: int = 600
    init_scale: float = 0.05
    divergence_threshold: float = 1.0e8
    tag: str = ""


@dataclass
class BridgeConfig(CommonConfig):
    ensemble: int = 32
    loss: str = "squared"


@dataclass
class BridgeCeConfig(BridgeConfig):
    loss: str = "cross_entropy"
    tag: str = "_ce"
    ensemble: int = 16  # shipped cross-entropy lane uses 16 seeds (not the 32 of the squared-loss bridge)


@dataclass
class BridgeNoShuffleConfig(BridgeConfig):
    """Without-replacement epoch-shuffle robustness lane: answers whether the
    bookkeeping identity survives when batches are drawn by permuting the
    training indices each epoch instead of i.i.d. with replacement.  Uses a
    seed family disjoint from every other lane (offset +700 on the shared
    SEED_SUBSET/SEED_BATCH/SEED_INIT bases)."""
    ensemble: int = 8
    tag: str = "_noshuffle"
    sampling: str = "epoch_shuffle"
    seed_offset: int = 700


@dataclass
class BridgeDepthConfig(CommonConfig):
    """Exploratory three-layer variant (both per-layer symmetry channels)."""
    ensemble: int = 8
    loss: str = "squared"
    tag: str = "_depth3"
    hidden1: int = 128
    hidden2: int = 64
    init_scales: tuple = (0.05, 0.12, 0.18)


@dataclass
class ControlConfig(CommonConfig):
    ensemble: int = 24
    alpha: float = 1.0
    beta: float = 0.9
    eps: float = 1.0e-8
    control_clip: float = 5.0
    eval_interval: int = 50


@dataclass
class GenericityConfig(CommonConfig):
    """Near-cancellation genericity sweep over (lr, hidden, init_scale)."""
    ensemble: int = 8
    lr_grid: tuple = (0.02, 0.05, 0.1)
    hidden_grid: tuple = (64, 128, 256)
    init_grid: tuple = (0.03, 0.05, 0.1)


@dataclass
class ControlAblationConfig(CommonConfig):
    """rWBC score-estimation ablations (oracle full-dataset score, no EMA)."""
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
        "dataset": "fashion_mnist",
        "bridge": asdict(BridgeConfig()),
        "bridge_ce": asdict(BridgeCeConfig()),
        "bridge_noshuffle": asdict(BridgeNoShuffleConfig()),
        "bridge_depth": asdict(BridgeDepthConfig()),
        "control": asdict(ControlConfig()),
        "genericity": asdict(GenericityConfig()),
        "control_ablation": asdict(ControlAblationConfig()),
        "run": {"show_progress": True},
    }


def output_root(project_root: Path) -> Path:
    return project_root / "outputs"


def dataset_cache_root(project_root: Path) -> Path:
    return project_root.parents[1] / "data_cache" / "fashion_mnist"
