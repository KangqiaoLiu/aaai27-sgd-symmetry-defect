from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

from . import VERSION


@dataclass
class CommonConfig:
    dim: int = 16
    hidden: int = 32
    teacher_hidden: int = 8
    train_size: int = 2048
    batch_size: int = 32
    lr: float = 0.05
    steps: int = 400
    init_scale: float = 0.30
    target_scale: float = 1.0
    divergence_threshold: float = 1.0e6
    tag: str = ""


@dataclass
class BridgeConfig(CommonConfig):
    ensemble: int = 24


@dataclass
class RestoringConfig(CommonConfig):
    ensemble: int = 12
    orbit_rhos: tuple = (-0.6, 0.0, 0.6)


@dataclass
class ControlConfig(CommonConfig):
    ensemble: int = 12
    alpha: float = 1.0
    beta: float = 0.9
    eps: float = 1.0e-8
    control_clip: float = 5.0
    eval_interval: int = 40


@dataclass
class ClosureConfig(CommonConfig):
    """Multi-step response closure of the hierarchy on the ReLU benchmark.

    Protocol mirrors the linear-benchmark closure lane; the kick grid spans
    early, mid, and late training on this benchmark's 400-step horizon.  The
    kick size is small enough that activation-boundary crossings within the
    finite-difference branches sit below the probe noise (the shipped
    common-random-number telescoping residual verifies this per run).
    """
    ensemble: int = 32
    kick_steps: tuple = (20, 120, 240)
    max_lag: int = 40
    probes_lhs: int = 48
    probes_rhs: int = 48
    finite_diff_h: float = 1.0e-5


def build_preset(name: str = "paper") -> Dict[str, Any]:
    if name != "paper":
        raise ValueError(f"Unknown preset: {name}")
    return {
        "version": VERSION,
        "bridge": asdict(BridgeConfig()),
        "restoring": asdict(RestoringConfig()),
        "control": asdict(ControlConfig()),
        "closure": asdict(ClosureConfig()),
        # Second hidden width, used only for the width-sensitivity check of the
        # bridge and control lanes; outputs are written to width-tagged folders.
        "bridge_wide": asdict(BridgeConfig(hidden=64, tag="_w64")),
        "control_wide": asdict(ControlConfig(hidden=64, tag="_w64")),
        "run": {"show_progress": True},
    }


def output_root(project_root: Path) -> Path:
    return project_root / "outputs"
