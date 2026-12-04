from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    from numba import njit, set_num_threads as numba_set_num_threads
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency path
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def deco(func):
            return func
        return deco

    def numba_set_num_threads(n: int) -> None:
        return None


@njit(cache=True, fastmath=True)
def _batch_stats_numba(a: np.ndarray, b: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dim = a.shape[0]
    ga = np.zeros(dim, dtype=np.float64)
    gb = np.zeros(dim, dtype=np.float64)
    batch = xb.shape[0]
    for i in range(batch):
        pred = 0.0
        for j in range(dim):
            pred += xb[i, j] * a[j] * b[j]
        err = pred - yb[i]
        for j in range(dim):
            ga[j] += err * xb[i, j] * b[j]
            gb[j] += err * xb[i, j] * a[j]
    inv_batch = 1.0 / batch
    for j in range(dim):
        ga[j] *= inv_batch
        gb[j] *= inv_batch
    return ga, gb


def fixed_dataset(seed: int, train_size: int, dim: int, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(train_size, dim))
    y = x @ target
    return x.astype(np.float64), y.astype(np.float64)


def batch_indices(seed: int, steps: int, train_size: int, batch_size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, train_size, size=(steps, batch_size))


def single_target(dim: int, scale: float) -> np.ndarray:
    i = np.arange(dim)
    v = np.cos(0.35 * i) + 0.25 * np.sin(0.11 * i)
    v = v / np.linalg.norm(v)
    return (scale * v).astype(np.float64)


def initial_two_block(seed: int, dim: int, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=scale, size=dim).astype(np.float64), rng.normal(scale=scale, size=dim).astype(np.float64)


def apply_exact_rescaling(a: np.ndarray, b: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    fac = np.exp(rho)
    return fac * a, b / fac


def minibatch_stats(a: np.ndarray, b: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if NUMBA_AVAILABLE:
        return _batch_stats_numba(a, b, xb, yb)
    pred = xb @ (a * b)
    err = pred - yb
    return (err[:, None] * (xb * b[None, :])).mean(0), (err[:, None] * (xb * a[None, :])).mean(0)


def noether_potential(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * float(np.dot(a, a) - np.dot(b, b))


def orbit_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, a) + np.dot(b, b))


def _safe_norm(x: np.ndarray) -> float:
    return float(np.sqrt(np.dot(x, x)) + 1.0e-12)


def _log_ratio(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.log(np.dot(a, a) + 1.0e-12) - np.log(np.dot(b, b) + 1.0e-12))


def full_loss(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray, wd: float = 0.0) -> float:
    pred = x @ (a * b)
    mse = 0.5 * float(np.mean((pred - y) ** 2))
    reg = 0.5 * wd * orbit_norm(a, b)
    return mse + reg


def apply_grad_clip(ga: np.ndarray, gb: np.ndarray, clip: float) -> Tuple[np.ndarray, np.ndarray, bool, float]:
    grad_norm = float(np.sqrt(np.dot(ga, ga) + np.dot(gb, gb)))
    if (not np.isfinite(clip)) or clip >= 1.0e11 or grad_norm <= clip or grad_norm == 0.0:
        return ga, gb, False, grad_norm
    scale = clip / grad_norm
    return ga * scale, gb * scale, True, grad_norm


def sgd_step(a: np.ndarray, b: np.ndarray, ga: np.ndarray, gb: np.ndarray, lr: float, wd: float):
    delta_a = -lr * (ga + wd * a)
    delta_b = -lr * (gb + wd * b)
    return a + delta_a, b + delta_b, delta_a, delta_b


def _iter_progress(iterable: Iterable, desc: str, enable: bool):
    return tqdm(iterable, desc=desc, leave=False) if enable else iterable


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(x.std(), 0.0) or np.allclose(y.std(), 0.0):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def run_exact_geometry(cfg: Dict, show_progress: bool = True) -> Dict:
    if NUMBA_AVAILABLE:
        try:
            numba_set_num_threads(int(cfg.get("numba_threads", 8)))
        except Exception:
            pass
    dim = int(cfg["dim"])
    train_size = int(cfg["train_size"])
    steps = int(cfg["steps"])
    batch_size = int(cfg["batch_size"])
    ensemble = int(cfg["ensemble"])
    eval_interval = int(cfg["eval_interval"])
    divergence_threshold = float(cfg["divergence_threshold"])
    target = single_target(dim, float(cfg["target_scale"]))
    scenarios: List[Tuple[str, float, float, float, str]] = []
    base_lr = float(cfg["base_lr"])
    base_wd = float(cfg["base_weight_decay"])
    base_clip = float(cfg["base_grad_clip"])
    scenarios += [(f"lr={lr:.3f}", float(lr), base_wd, base_clip, "lr") for lr in cfg["lr_sweep"]]
    scenarios += [(f"wd={wd:.1e}", base_lr, float(wd), base_clip, "wd") for wd in cfg["wd_sweep"]]
    scenarios += [(f"clip={'inf' if float(clip) >= 1.0e11 else f'{float(clip):.2f}'}", base_lr, base_wd, float(clip), "clip") for clip in cfg["clip_sweep"]]
    eval_steps = np.arange(0, steps + 1, eval_interval)
    eval_set = set(int(v) for v in eval_steps.tolist())
    if eval_steps[-1] != steps:
        eval_steps = np.append(eval_steps, steps)
        eval_set.add(steps)

    seed_rows = []
    traj_rows = []
    for seed in _iter_progress(range(ensemble), "exact geometry", show_progress):
        x, y = fixed_dataset(1000 + seed, train_size, dim, target)
        a0, b0 = initial_two_block(2000 + seed, dim, float(cfg["init_scale"]))
        a0, b0 = apply_exact_rescaling(a0, b0, float(cfg["orbit_rho_init"]))
        c0 = noether_potential(a0, b0)
        log_ratio0 = _log_ratio(a0, b0)
        for scenario_index, (scenario, lr, wd, grad_clip, axis) in enumerate(scenarios):
            batches = batch_indices(3000 + seed + 100 * scenario_index, steps, train_size, batch_size)
            a, b = a0.copy(), b0.copy()
            defect_series, eff_series = [], []
            stoch_series, explicit_series = [], []
            tangent_series, log_ratio_rate_series = [], []
            radial_fraction_series, clip_series = [], []
            decomp_max_residual = 0.0
            max_norm = orbit_norm(a, b)
            diverged = False
            for k in range(steps):
                idx = batches[k]
                xb, yb = x[idx], y[idx]
                ga, gb = minibatch_stats(a, b, xb, yb)
                ga, gb, clip_activated, grad_norm = apply_grad_clip(ga, gb, grad_clip)
                c_curr = noether_potential(a, b)
                log_ratio_curr = _log_ratio(a, b)
                norm_curr = orbit_norm(a, b)
                a_next, b_next, delta_a, delta_b = sgd_step(a, b, ga, gb, lr, wd)
                c_next = noether_potential(a_next, b_next)
                log_ratio_next = _log_ratio(a_next, b_next)
                norm_next = orbit_norm(a_next, b_next)
                defect_rate = (c_next - c_curr) / lr
                # Exact per-step decomposition of the drift rate: because the
                # (clipped) batch gradient is exactly orthogonal to the symmetry
                # tangent for this model (theta^T A g = 0 per sample), one has
                # Delta C/eta = -wd (2 - eta wd) C + (eta/2)(||g_a||^2 - ||g_b||^2)
                # with no cross term.  The first piece is the explicit breaking
                # from weight decay, the second the stochastic finite-step piece.
                explicit_rate = -wd * (2.0 - lr * wd) * c_curr
                stoch_rate = 0.5 * lr * (float(np.dot(ga, ga)) - float(np.dot(gb, gb)))
                decomp_max_residual = max(decomp_max_residual, abs(defect_rate - explicit_rate - stoch_rate))
                tangent = np.concatenate([a, -b])
                delta = np.concatenate([delta_a, delta_b])
                tangent_rate = abs(float(np.dot(delta, tangent))) / (lr * (_safe_norm(tangent) ** 2))
                delta_a_norm = _safe_norm(delta_a)
                delta_b_norm = _safe_norm(delta_b)
                radial_a = abs(float(np.dot(delta_a, a))) / (delta_a_norm * _safe_norm(a))
                radial_b = abs(float(np.dot(delta_b, b))) / (delta_b_norm * _safe_norm(b))
                layer_radial_fraction = 0.5 * (radial_a + radial_b)
                log_ratio_rate = abs(log_ratio_next - log_ratio_curr) / lr
                effective_lr_proxy = 0.5 * lr * (1.0 / (np.dot(a, a) + 1.0e-12) + 1.0 / (np.dot(b, b) + 1.0e-12))
                defect_series.append(abs(defect_rate))
                stoch_series.append(abs(stoch_rate))
                explicit_series.append(abs(explicit_rate))
                eff_series.append(effective_lr_proxy)
                tangent_series.append(tangent_rate)
                log_ratio_rate_series.append(log_ratio_rate)
                radial_fraction_series.append(layer_radial_fraction)
                clip_series.append(float(clip_activated))
                a, b = a_next, b_next
                max_norm = max(max_norm, norm_next)
                if (k + 1) in eval_set:
                    traj_rows.append({
                        "benchmark": "exact_geometry",
                        "scenario": scenario,
                        "axis": axis,
                        "seed": seed,
                        "step": int(k + 1),
                        "lr": float(lr),
                        "weight_decay": float(wd),
                        "grad_clip": float(grad_clip),
                        "loss": float(full_loss(a, b, x, y, wd)),
                        "abs_defect_rate": float(abs(defect_rate)),
                        "abs_stoch_defect_rate": float(abs(stoch_rate)),
                        "abs_explicit_rate": float(abs(explicit_rate)),
                        "effective_lr_proxy": float(effective_lr_proxy),
                        "symmetry_tangent_rate": float(tangent_rate),
                        "abs_log_ratio_rate": float(log_ratio_rate),
                        "layer_radial_fraction": float(layer_radial_fraction),
                        "orbit_norm": float(norm_next),
                        "clip_activated": float(clip_activated),
                        "grad_norm_before_clip": float(grad_norm),
                        "C": float(c_next),
                        "log_ratio": float(log_ratio_next),
                        "abs_excursion": float(abs(c_next - c0)),
                        "abs_log_ratio_excursion": float(abs(log_ratio_next - log_ratio0)),
                    })
                if (not np.isfinite(a).all()) or (not np.isfinite(b).all()) or norm_next > divergence_threshold:
                    diverged = True
                    break
            defect_arr = np.asarray(defect_series, dtype=float)
            stoch_arr = np.asarray(stoch_series, dtype=float)
            explicit_arr = np.asarray(explicit_series, dtype=float)
            eff_arr = np.asarray(eff_series, dtype=float)
            tangent_arr = np.asarray(tangent_series, dtype=float)
            log_ratio_arr = np.asarray(log_ratio_rate_series, dtype=float)
            radial_arr = np.asarray(radial_fraction_series, dtype=float)
            clip_arr = np.asarray(clip_series, dtype=float)
            tail = max(8, len(defect_arr) // 4) if len(defect_arr) else 0
            seed_rows.append({
                "benchmark": "exact_geometry",
                "scenario": scenario,
                "axis": axis,
                "seed": seed,
                "lr": lr,
                "weight_decay": wd,
                "grad_clip": grad_clip,
                "diverged": diverged,
                "final_loss": float("nan") if diverged else float(full_loss(a, b, x, y, wd)),
                "mean_abs_defect_rate": float(defect_arr.mean()) if defect_arr.size else float("nan"),
                "tail_abs_defect_rate": float(defect_arr[-tail:].mean()) if defect_arr.size else float("nan"),
                "mean_abs_stoch_defect_rate": float(stoch_arr.mean()) if stoch_arr.size else float("nan"),
                "tail_abs_stoch_defect_rate": float(stoch_arr[-tail:].mean()) if stoch_arr.size else float("nan"),
                "mean_abs_explicit_rate": float(explicit_arr.mean()) if explicit_arr.size else float("nan"),
                "decomp_max_abs_residual": float(decomp_max_residual),
                "mean_effective_lr_proxy": float(eff_arr.mean()) if eff_arr.size else float("nan"),
                "mean_symmetry_tangent_rate": float(tangent_arr.mean()) if tangent_arr.size else float("nan"),
                "mean_abs_log_ratio_rate": float(log_ratio_arr.mean()) if log_ratio_arr.size else float("nan"),
                "mean_layer_radial_fraction": float(radial_arr.mean()) if radial_arr.size else float("nan"),
                "clip_activation_rate": float(clip_arr.mean()) if clip_arr.size else float("nan"),
                "corr_defect_effective_lr": _corr(defect_arr, eff_arr),
                "corr_defect_symmetry_tangent": _corr(defect_arr, tangent_arr),
                "corr_defect_log_ratio_rate": _corr(defect_arr, log_ratio_arr),
                "corr_defect_layer_radial_fraction": _corr(defect_arr, radial_arr),
                "corr_stoch_effective_lr": _corr(stoch_arr, eff_arr),
                "corr_stoch_symmetry_tangent": _corr(stoch_arr, tangent_arr),
                "corr_stoch_log_ratio_rate": _corr(stoch_arr, log_ratio_arr),
                "corr_stoch_layer_radial_fraction": _corr(stoch_arr, radial_arr),
                "max_orbit_norm": float(max_norm),
                "final_abs_excursion": float(abs(noether_potential(a, b) - c0)) if not diverged else float("nan"),
                "final_abs_log_ratio_excursion": float(abs(_log_ratio(a, b) - log_ratio0)) if not diverged else float("nan"),
            })
    return {"seed_df": pd.DataFrame(seed_rows), "traj_df": pd.DataFrame(traj_rows), "scenarios": [s[0] for s in scenarios], "eval_steps": eval_steps}
