from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

from . import VERSION


@dataclass
class ExactGeometryConfig:
    dim: int = 48
    train_size: int = 4096
    steps: int = 960
    batch_size: int = 24
    ensemble: int = 12
    init_scale: float = 0.18
    target_scale: float = 0.80
    orbit_rho_init: float = 1.15
    base_lr: float = 0.045
    base_weight_decay: float = 0.0
    base_grad_clip: float = 1.0e12
    lr_sweep: Tuple[float, ...] = (0.020, 0.040, 0.080, 0.120)
    wd_sweep: Tuple[float, ...] = (0.0, 2.0e-4, 8.0e-4, 2.0e-3)
    clip_sweep: Tuple[float, ...] = (1.0e12, 1.0, 0.50, 0.25)
    eval_interval: int = 12
    divergence_threshold: float = 1.0e7
    numba_threads: int = 8
    predictive_horizon_points: int = 4
    predictive_window_stride: int = 4
    matched_eff_bins: int = 4
    matched_progress_bins: int = 4
    matched_orbit_bins: int = 3


@dataclass
class BNRegimeConfig:
    dataset_name: str = "fashion_mnist_openml"
    hidden_width: int = 768
    steps: int = 3400
    batch_size: int = 24
    ensemble: int = 7
    train_subset: int = 6000
    val_subset: int = 2500
    init_scale: float = 0.006
    base_grad_clip: float = 1.0e12
    lr_grid: Tuple[float, ...] = (0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80)
    wd_grid: Tuple[float, ...] = (0.0, 1.0e-3, 2.0e-3, 4.0e-3, 8.0e-3)
    eval_interval: int = 8
    divergence_loss: float = 10.0
    divergence_norm: float = 1.0e7
    periodicity_tail: int = 128
    periodicity_amplitude_threshold: float = 0.07
    periodicity_peak_threshold: float = 0.20
    periodicity_zero_cross_threshold: float = 0.10
    periodicity_trend_cap: float = 1.20
    device: str = "auto"
    torch_threads: int = 10


@dataclass
class PlotConfig:
    dpi: int = 200


@dataclass
class RunConfig:
    show_progress: bool = True


@dataclass
class CacheConfig:
    dataset_root: str = "data_cache"


def build_preset(name: str = "paper") -> Dict[str, Any]:
    if name == "paper":
        exact = ExactGeometryConfig(
            ensemble=64,
            predictive_horizon_points=4,
            predictive_window_stride=4,
            matched_eff_bins=4,
            matched_progress_bins=4,
            matched_orbit_bins=3,
            numba_threads=8,
        )
        bn = BNRegimeConfig()
        run = RunConfig(show_progress=True)
    elif name == "smoke":
        exact = ExactGeometryConfig(
            train_size=512,
            steps=96,
            batch_size=16,
            ensemble=2,
            lr_sweep=(0.03, 0.08),
            wd_sweep=(0.0, 8.0e-4),
            clip_sweep=(1.0e12, 0.5),
            eval_interval=8,
            numba_threads=2,
            predictive_horizon_points=2,
            predictive_window_stride=2,
            matched_eff_bins=2,
            matched_progress_bins=2,
            matched_orbit_bins=2,
        )
        bn = BNRegimeConfig(
            dataset_name="digits_local",
            hidden_width=128,
            steps=180,
            batch_size=32,
            ensemble=1,
            train_subset=600,
            val_subset=200,
            init_scale=0.02,
            lr_grid=(0.20, 0.80),
            wd_grid=(0.0, 8.0e-3),
            eval_interval=6,
            periodicity_tail=16,
            periodicity_amplitude_threshold=0.05,
            periodicity_peak_threshold=0.20,
            periodicity_zero_cross_threshold=0.08,
            periodicity_trend_cap=1.30,
            device="cpu",
            torch_threads=2,
        )
        run = RunConfig(show_progress=False)
    else:
        raise ValueError(f"Unsupported preset: {name}")
    return {
        "version": VERSION,
        "preset": name,
        "exact_geometry": asdict(exact),
        "bn_regime": asdict(bn),
        "plot": asdict(PlotConfig()),
        "run": asdict(run),
        "cache": asdict(CacheConfig()),
    }


def output_root(project_root: Path, run_id: str | None = None) -> Path:
    return project_root / "outputs"
