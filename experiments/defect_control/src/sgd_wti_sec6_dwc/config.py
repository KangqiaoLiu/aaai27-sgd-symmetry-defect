from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

from . import VERSION


@dataclass
class AlgorithmConfig:
    dim: int = 32
    train_size: int = 4096
    steps: int = 640
    batch_size: int = 32
    lr: float = 0.025
    ensemble: int = 12
    init_scale: float = 0.20
    target_scale: float = 0.75
    orbit_rho_init: float = 1.0
    alpha_grid: Tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
    controller_families: Tuple[str, ...] = ("rwbc", "dwc_f", "dwc_o", "dwc_a", "dwc_f_ind")
    trajectory_alpha: float = 1.0
    beta: float = 0.90
    eps: float = 1.0e-8
    sensitivity_floor: float = 1.0e-8
    adaptive_gain_cap: float = 2.5
    control_clip: float = 5.0
    eval_interval: int = 16
    divergence_threshold: float = 1.0e6


@dataclass
class PlotConfig:
    dpi: int = 200
    figsize_main: tuple = (7.6, 6.8)
    figsize_summary: tuple = (7.6, 6.8)


@dataclass
class RunConfig:
    show_progress: bool = True


def build_preset(name: str = "paper") -> Dict[str, Any]:
    if name != "paper":
        raise ValueError(f"Only the manuscript-grade preset is supported, got: {name}")
    algorithm = AlgorithmConfig()
    plot = PlotConfig()
    run = RunConfig()
    return {
        "version": VERSION,
        "preset": "paper",
        "algorithm": asdict(algorithm),
        "plot": asdict(plot),
        "run": asdict(run),
    }


def output_root(project_root: Path) -> Path:
    return project_root / "outputs"
