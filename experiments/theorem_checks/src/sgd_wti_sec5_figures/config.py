from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional

from . import VERSION


@dataclass
class DiscreteBridgeConfig:
    dim: int = 32
    train_size: int = 4096
    steps: int = 220
    batch_size: int = 64
    lr: float = 0.025
    ensemble: int = 100
    init_scale: float = 0.20
    target_scale: float = 0.75
    smooth_window: int = 25


@dataclass
class MixedResponseConfig:
    dim: int = 32
    train_size: int = 4096
    steps: int = 180
    batch_size: int = 64
    lr: float = 0.025
    ensemble: int = 20
    init_scale: float = 0.20
    target_scale: float = 0.75
    pulse_h: float = 1.0e-3
    pulse_h_values: tuple = (2.0e-3, 1.0e-3, 5.0e-4)
    pulse_steps: tuple = (20, 55, 90, 125)
    response_window: int = 18
    probe_lags: tuple = (1, 5)


@dataclass
class BalanceSelectionConfig:
    dim: int = 32
    train_size: int = 4096
    steps: int = 720
    batch_size: int = 16
    lr: float = 0.025
    ensemble: int = 12
    init_scale: float = 0.20
    target_scale: float = 0.75
    orbit_rhos: tuple = (-1.2, -0.6, 0.0, 0.6, 1.2)


@dataclass
class ObservableDefectConfig:
    dim: int = 32
    train_size: int = 4096
    steps: int = 180
    batch_size: int = 64
    lr: float = 0.025
    ensemble: int = 10
    init_scale: float = 0.20
    target_scale: float = 0.75
    checkpoint_steps: tuple = (0, 30, 60, 90, 120, 150, 180)
    probe_batches_lhs: int = 256
    probe_batches_rhs: int = 256
    finite_diff_h: float = 1.0e-3
    eta_factors: tuple = (4.0, 2.0, 1.0, 0.5, 0.25, 0.125)
    eta_probe_batches: int = 256
    eta_checkpoint: int = 60


@dataclass
class ResponseClosureConfig:
    dim: int = 32
    train_size: int = 4096
    steps: int = 180
    batch_size: int = 64
    lr: float = 0.025
    ensemble: int = 16
    init_scale: float = 0.20
    target_scale: float = 0.75
    kick_steps: tuple = (20, 60, 120)
    max_lag: int = 40
    probes_lhs: int = 48
    probes_rhs: int = 48
    finite_diff_h: float = 1.0e-3


@dataclass
class DefectRemainderConfig:
    dim: int = 32
    train_size: int = 4096
    steps: int = 180
    batch_size: int = 64
    lr: float = 0.025
    ensemble: int = 10
    init_scale: float = 0.20
    target_scale: float = 0.75
    checkpoint: int = 60
    betas: tuple = (0.0, 0.5, 1.0)
    eta_factors: tuple = (4.0, 2.0, 1.0, 0.5, 0.25, 0.125)
    probe_batches: int = 256
    bound_s_grid: int = 9


@dataclass
class PlotConfig:
    dpi: int = 200
    figsize_bridge: tuple = (7.4, 6.8)
    figsize_response: tuple = (7.4, 6.8)
    figsize_balance: tuple = (7.6, 6.8)
    figsize_observable: tuple = (7.4, 6.4)


@dataclass
class RunConfig:
    show_progress: bool = True


@dataclass
class ExactnessConfig:
    """Three-level drift comparison on the quartic Noether potential C_beta."""
    dim: int = 32
    train_size: int = 4096
    batch_size: int = 64
    init_scale: float = 0.20
    target_scale: float = 0.75
    orbit_offset: float = 0.0
    beta: float = 4.0
    ensemble: int = 32
    steps: int = 220
    eta_grid: tuple = (0.05,)
    onestep_ensemble: int = 16
    warm_steps: int = 20
    warm_lr: float = 0.05
    onestep_eta_grid: tuple = (0.1, 0.2, 0.4, 0.6, 0.8)
    n_probes: int = 1000000


def build_preset(name: str = "paper") -> Dict[str, Any]:
    if name != "paper":
        raise ValueError(f"Only the manuscript-grade preset is supported, got: {name}")
    bridge = DiscreteBridgeConfig()
    response = MixedResponseConfig()
    balance = BalanceSelectionConfig()
    observable = ObservableDefectConfig()
    closure = ResponseClosureConfig()
    remainder = DefectRemainderConfig()
    plot = PlotConfig()
    run = RunConfig()
    return {
        "version": VERSION,
        "preset": "paper",
        "bridge": asdict(bridge),
        "response": asdict(response),
        "balance": asdict(balance),
        "observable_defect": asdict(observable),
        "response_closure": asdict(closure),
        "defect_remainder": asdict(remainder),
        "exactness": asdict(ExactnessConfig()),
        "plot": asdict(plot),
        "run": asdict(run),
    }


def output_root(project_root: Path, run_id: Optional[str] = None) -> Path:
    return project_root / "outputs"
