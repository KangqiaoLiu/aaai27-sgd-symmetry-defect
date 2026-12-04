from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .benchmarks import (
    apply_exact_rescaling,
    batch_grads_and_score,
    batch_indices,
    batch_mean_grads,
    forward,
    full_dataset_stats,
    initial_params,
    noether_potential,
    orbit_norm_sq,
    teacher_dataset,
)
from .io_utils import save_dataframe, save_json, save_npz

# Seed families are disjoint from every other package in this repository.
SEED_DATA, SEED_BATCH, SEED_INIT = 41000, 42000, 43000


def _iter_progress(iterable: Iterable, desc: str, enable: bool):
    if enable:
        return tqdm(iterable, desc=desc, leave=False)
    return iterable


def _stderr(x: np.ndarray) -> np.ndarray:
    if x.shape[0] <= 1:
        return np.zeros(x.shape[1:], dtype=float)
    n_eff = np.maximum(np.sum(np.isfinite(x), axis=0), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanstd(x, axis=0, ddof=1) / np.sqrt(n_eff)


def _rel_rmse(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.sqrt(np.mean(a**2))
    if denom <= 0.0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)) / denom)


def _diverged(w: np.ndarray, v: np.ndarray, threshold: float) -> bool:
    return (not np.isfinite(w).all()) or (not np.isfinite(v).all()) or orbit_norm_sq(w, v) > threshold


def run_bridge(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]

    all_drift = np.full((ensemble, steps), np.nan)
    all_pred = np.full((ensemble, steps), np.nan)
    all_noise = np.full((ensemble, steps), np.nan)
    all_loss = np.full((ensemble, steps), np.nan)
    diverged = np.zeros(ensemble, dtype=bool)

    for seed in _iter_progress(range(ensemble), desc="mlp bridge", enable=show_progress):
        x, y = teacher_dataset(SEED_DATA + seed, cfg["train_size"], cfg["dim"], cfg["teacher_hidden"], cfg["target_scale"])
        batches = batch_indices(SEED_BATCH + seed, steps, cfg["train_size"], batch_size)
        w, v = initial_params(SEED_INIT + seed, cfg["hidden"], cfg["dim"], cfg["init_scale"])
        c_curr = noether_potential(w, v)
        for k in range(steps):
            stats = full_dataset_stats(w, v, x, y, lr, batch_size)
            all_pred[seed, k] = stats["predicted_drift"]
            all_noise[seed, k] = stats["noise_term"]
            all_loss[seed, k] = stats["loss"]
            idx = batches[k]
            g_w, g_v = batch_mean_grads(w, v, x[idx], y[idx])
            w = w - lr * g_w
            v = v - lr * g_v
            c_next = noether_potential(w, v)
            all_drift[seed, k] = (c_next - c_curr) / lr
            c_curr = c_next
            if _diverged(w, v, cfg["divergence_threshold"]):
                diverged[seed] = True
                break

    keep = ~diverged
    mean_drift = np.nanmean(all_drift[keep], axis=0)
    mean_pred = np.nanmean(all_pred[keep], axis=0)
    mean_noise = np.nanmean(all_noise[keep], axis=0)
    cum_drift = np.cumsum(mean_drift)
    cum_pred = np.cumsum(mean_pred)
    cum_noise = np.cumsum(mean_noise)
    seed_cum_drift = np.cumsum(all_drift[keep], axis=1)
    seed_cum_pred = np.cumsum(all_pred[keep], axis=1)
    seed_cum_noise = np.cumsum(all_noise[keep], axis=1)

    summary = {
        "ensemble": int(ensemble),
        "ensemble_kept": int(keep.sum()),
        "divergence_count": int(diverged.sum()),
        "cumulative_obs": float(cum_drift[-1]),
        "cumulative_pred": float(cum_pred[-1]),
        "cumulative_noise": float(cum_noise[-1]),
        "diffusion_shortfall": float(cum_drift[-1] / cum_noise[-1]) if cum_noise[-1] != 0 else float("nan"),
        "cumulative_rel_rmse_total": _rel_rmse(cum_drift, cum_pred),
        "cumulative_rel_rmse_diffusion": _rel_rmse(cum_drift, cum_noise),
        "cumulative_corr_total": float(np.corrcoef(cum_drift, cum_pred)[0, 1]),
        "raw_rel_rmse_total": _rel_rmse(mean_drift, mean_pred),
        "final_loss_mean": float(np.nanmean(all_loss[keep, -1])),
    }

    out = out_root / "data" / "nonlinear_mlp" / f"bridge{cfg.get('tag', '')}"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "series.csv", pd.DataFrame({
        "step": np.arange(steps),
        "observed_drift": mean_drift,
        "predicted_total": mean_pred,
        "noise_term": mean_noise,
        "cumulative_observed_drift": cum_drift,
        "cumulative_predicted_total": cum_pred,
        "cumulative_noise_term": cum_noise,
        "cum_drift_band": _stderr(seed_cum_drift),
        "cum_pred_band": _stderr(seed_cum_pred),
        "cum_noise_band": _stderr(seed_cum_noise),
    }))
    save_npz(out / "arrays.npz", all_drift=all_drift, all_pred=all_pred, all_noise=all_noise, all_loss=all_loss, diverged=diverged)
    save_json(out / "meta.json", {**cfg, **summary})
    return {"summary": summary, "series": {
        "steps": np.arange(steps), "cum_drift": cum_drift, "cum_pred": cum_pred, "cum_noise": cum_noise,
        "cum_drift_band": _stderr(seed_cum_drift)}}


def run_restoring(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    rhos = np.array(cfg["orbit_rhos"], dtype=float)
    n_rho = len(rhos)

    all_C = np.full((ensemble, n_rho, steps + 1), np.nan)
    all_drift = np.full((ensemble, n_rho, steps), np.nan)
    all_pred = np.full((ensemble, n_rho, steps), np.nan)
    diverged = np.zeros((ensemble, n_rho), dtype=bool)

    for seed in _iter_progress(range(ensemble), desc="mlp restoring", enable=show_progress):
        x, y = teacher_dataset(SEED_DATA + 500 + seed, cfg["train_size"], cfg["dim"], cfg["teacher_hidden"], cfg["target_scale"])
        batches = batch_indices(SEED_BATCH + 500 + seed, steps, cfg["train_size"], batch_size)
        w0, v0 = initial_params(SEED_INIT + 500 + seed, cfg["hidden"], cfg["dim"], cfg["init_scale"])
        for j, rho in enumerate(rhos):
            w, v = apply_exact_rescaling(w0, v0, rho)
            all_C[seed, j, 0] = noether_potential(w, v)
            for k in range(steps):
                all_pred[seed, j, k] = full_dataset_stats(w, v, x, y, lr, batch_size)["predicted_drift"]
                idx = batches[k]
                g_w, g_v = batch_mean_grads(w, v, x[idx], y[idx])
                w = w - lr * g_w
                v = v - lr * g_v
                all_C[seed, j, k + 1] = noether_potential(w, v)
                all_drift[seed, j, k] = (all_C[seed, j, k + 1] - all_C[seed, j, k]) / lr
                if _diverged(w, v, cfg["divergence_threshold"]):
                    diverged[seed, j] = True
                    all_C[seed, j, k + 2:] = np.nan
                    break

    c0 = all_C[:, :, [0]]
    scale0 = np.where(np.abs(c0) > 1.0e-12, c0, 1.0e-12)
    norm_C = all_C / scale0
    final_ratio = np.abs(all_C[:, :, -1]) / np.abs(c0[:, :, 0])
    contraction = 1.0 - final_ratio

    mean_drift_j = np.nanmean(all_drift, axis=0)  # (rho, steps)
    mean_pred_j = np.nanmean(all_pred, axis=0)

    rows: List[Dict[str, float]] = []
    for j, rho in enumerate(rhos):
        col = contraction[:, j]
        col = col[np.isfinite(col)]
        mean = float(col.mean())
        sd = float(col.std(ddof=1)) if len(col) > 1 else float("nan")
        sem = sd / np.sqrt(len(col)) if len(col) > 1 else float("nan")
        # Per-seed net symmetry drift over the horizon and its t statistic:
        # the sign structure across offsets locates the noise-balance locus.
        net_drift_seed = np.nansum(all_drift[:, j, :], axis=1)
        nd_mean = float(net_drift_seed.mean())
        nd_sem = float(net_drift_seed.std(ddof=1) / np.sqrt(len(net_drift_seed))) if len(net_drift_seed) > 1 else float("nan")
        rows.append({
            "rho": float(rho),
            "contraction_mean": mean,
            "contraction_sd": sd,
            "contraction_sem": sem,
            "contraction_t": mean / sem if sem and sem > 0 else float("nan"),
            "net_drift_mean": nd_mean,
            "net_drift_sem": nd_sem,
            "net_drift_t": nd_mean / nd_sem if nd_sem and nd_sem > 0 else float("nan"),
            "drift_pred_corr": float(np.corrcoef(mean_drift_j[j], mean_pred_j[j])[0, 1]),
            "mean_predicted_drift": float(np.nanmean(mean_pred_j[j])),
            "ensemble": int(len(col)),
            "divergence_count": int(diverged[:, j].sum()),
        })
    stats_df = pd.DataFrame(rows)

    out = out_root / "data" / "nonlinear_mlp" / f"restoring{cfg.get('tag', '')}"
    out.mkdir(parents=True, exist_ok=True)
    mean_norm_C = np.nanmean(norm_C, axis=0)
    series_rows: List[Dict[str, float]] = []
    for j, rho in enumerate(rhos):
        for k in range(steps + 1):
            series_rows.append({
                "rho": float(rho),
                "step": int(k),
                "mean_normalized_C": float(mean_norm_C[j, k]),
                "mean_drift": float(mean_drift_j[j, k]) if k < steps else float("nan"),
                "mean_predicted_drift": float(mean_pred_j[j, k]) if k < steps else float("nan"),
            })
    save_dataframe(out / "series.csv", pd.DataFrame(series_rows))
    save_dataframe(out / "contraction_stats.csv", stats_df)
    save_npz(out / "arrays.npz", all_C=all_C, all_drift=all_drift, all_pred=all_pred, diverged=diverged)
    save_json(out / "meta.json", {**cfg})
    return {"stats": stats_df, "series": {"steps": np.arange(steps + 1), "rhos": rhos,
            "mean_norm_C": mean_norm_C, "band_norm_C": _stderr(norm_C)}}


def _control_update(w, v, g_w, g_v, lr, u):
    return w - lr * g_w - lr * u * w, v - lr * g_v + lr * u * v


def run_control(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    alpha, beta, eps, control_clip = cfg["alpha"], cfg["beta"], cfg["eps"], cfg["control_clip"]
    sigma2 = lr / (2.0 * batch_size)
    methods = ["sgd", "rwbc", "dwc_f"]
    n_m = len(methods)
    eval_interval = int(cfg["eval_interval"])

    C = np.full((ensemble, n_m, steps + 1), np.nan)
    excursion = np.full((ensemble, n_m, steps + 1), np.nan)
    drift_abs = np.full((ensemble, n_m, steps), np.nan)
    diverged = np.zeros((ensemble, n_m), dtype=bool)
    final_loss = np.full((ensemble, n_m), np.nan)

    for seed in _iter_progress(range(ensemble), desc="mlp control", enable=show_progress):
        x, y = teacher_dataset(SEED_DATA + 900 + seed, cfg["train_size"], cfg["dim"], cfg["teacher_hidden"], cfg["target_scale"])
        batches = batch_indices(SEED_BATCH + 900 + seed, steps, cfg["train_size"], batch_size)
        w0, v0 = initial_params(SEED_INIT + 900 + seed, cfg["hidden"], cfg["dim"], cfg["init_scale"])
        c0 = noether_potential(w0, v0)
        for m, method in enumerate(methods):
            w, v = w0.copy(), v0.copy()
            ema_score = 0.0
            ema_drift = 0.0
            C[seed, m, 0] = c0
            excursion[seed, m, 0] = 0.0
            for k in range(steps):
                idx = batches[k]
                xb, yb = x[idx], y[idx]
                g_w, g_v, score = batch_grads_and_score(w, v, xb, yb)
                ema_score = beta * ema_score + (1.0 - beta) * score
                c_curr = noether_potential(w, v)
                c_sgd = noether_potential(w - lr * g_w, v - lr * g_v)
                d_meas = (c_sgd - c_curr) / lr
                ema_drift = beta * ema_drift + (1.0 - beta) * d_meas
                g_norm_sq = orbit_norm_sq(w, v)
                if method == "sgd":
                    u = 0.0
                elif method == "rwbc":
                    u = float(np.clip(alpha * sigma2 * ema_score / (g_norm_sq + eps), -control_clip, control_clip))
                else:  # dwc_f
                    u = float(np.clip(alpha * ema_drift / (g_norm_sq + eps), -control_clip, control_clip))
                w, v = _control_update(w, v, g_w, g_v, lr, u)
                c_next = noether_potential(w, v)
                C[seed, m, k + 1] = c_next
                excursion[seed, m, k + 1] = abs(c_next - c0)
                drift_abs[seed, m, k] = abs((c_next - c_curr) / lr)
                if _diverged(w, v, cfg["divergence_threshold"]):
                    diverged[seed, m] = True
                    break
            if not diverged[seed, m]:
                _, _, f = forward(w, v, x)
                final_loss[seed, m] = 0.5 * float(np.mean((f - y) ** 2))

    seed_rows: List[Dict[str, float]] = []
    for seed in range(ensemble):
        for m, method in enumerate(methods):
            seed_rows.append({
                "seed": seed,
                "method": method,
                "diverged": bool(diverged[seed, m]),
                "auc_abs_excursion": float(np.nanmean(excursion[seed, m])),
                "mean_abs_raw_drift": float(np.nanmean(drift_abs[seed, m])),
                "final_full_loss": float(final_loss[seed, m]),
            })
    seed_df = pd.DataFrame(seed_rows)
    base = seed_df[seed_df["method"] == "sgd"].set_index("seed")
    summary_rows: List[Dict[str, float]] = []
    for method in methods:
        sub = seed_df[seed_df["method"] == method].set_index("seed")
        joined = sub.join(base[["auc_abs_excursion", "mean_abs_raw_drift", "final_full_loss"]], rsuffix="_sgd")
        summary_rows.append({
            "method": method,
            "alpha": float(alpha) if method != "sgd" else 0.0,
            "divergence_rate": float(sub["diverged"].mean()),
            "paired_auc_abs_excursion_ratio_vs_sgd": float((joined["auc_abs_excursion"] / joined["auc_abs_excursion_sgd"]).mean()),
            "paired_mean_abs_raw_drift_ratio_vs_sgd": float((joined["mean_abs_raw_drift"] / joined["mean_abs_raw_drift_sgd"]).mean()),
            "paired_final_loss_gap_vs_sgd": float((joined["final_full_loss"] - joined["final_full_loss_sgd"]).mean()),
        })
    summary_df = pd.DataFrame(summary_rows)

    out = out_root / "data" / "nonlinear_mlp" / f"control{cfg.get('tag', '')}"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "seed_metrics.csv", seed_df)
    save_dataframe(out / "summary_metrics.csv", summary_df)
    mean_exc = np.nanmean(excursion, axis=0)
    traj_rows: List[Dict[str, float]] = []
    for m, method in enumerate(methods):
        for k in range(steps + 1):
            traj_rows.append({"method": method, "step": int(k), "mean_abs_excursion": float(mean_exc[m, k])})
    save_dataframe(out / "mean_trajectories.csv", pd.DataFrame(traj_rows))
    save_npz(out / "arrays.npz", C=C, excursion=excursion, drift_abs=drift_abs, diverged=diverged, final_loss=final_loss)
    save_json(out / "meta.json", {**cfg, "methods": methods, "eval_interval": eval_interval})
    return {"summary": summary_df, "series": {"steps": np.arange(steps + 1), "methods": methods,
            "mean_excursion": mean_exc, "band_excursion": _stderr(excursion)}}
