from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .benchmarks import (
    batch_grads_and_score,
    batch_indices,
    batch_indices_epoch_shuffle,
    batch_mean_grads,
    batch_mean_grads3,
    eval_metrics,
    full_dataset_stats,
    full_dataset_stats3,
    initial_params,
    initial_params3,
    noether3,
    noether_potential,
    orbit_norm_sq,
    subsample_split,
)
from .io_utils import save_dataframe, save_json, save_npz

# Seed families are disjoint from every other package in this repository.
SEED_SUBSET, SEED_BATCH, SEED_INIT = 91000, 92000, 93000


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


def run_bridge(cfg: Dict[str, Any], raw: Dict[str, np.ndarray], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    """Run the squared/cross-entropy Fashion-MNIST bridge lane.

    cfg["sampling"] selects the mini-batch sampler:
      "replacement"   (default) -- i.i.d. with-replacement batches, matching
                                    the paper's main bridge lane exactly.
      "epoch_shuffle"           -- without-replacement epoch-shuffled batches
                                    (permute the training indices each epoch,
                                    slice into consecutive batches), used by
                                    the bridge_noshuffle robustness lane.
    cfg["seed_offset"] (default 0) selects a seed family disjoint from every
    other lane; existing callers (bridge, bridge_ce) omit both keys and are
    therefore byte-identical to the pre-existing behavior.
    """
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    loss = cfg.get("loss", "squared")
    sampling = cfg.get("sampling", "replacement")
    seed_offset = cfg.get("seed_offset", 0)

    all_drift = np.full((ensemble, steps), np.nan)
    all_pred = np.full((ensemble, steps), np.nan)
    all_noise = np.full((ensemble, steps), np.nan)
    all_loss = np.full((ensemble, steps), np.nan)
    diverged = np.zeros(ensemble, dtype=bool)

    for seed in _iter_progress(range(ensemble), desc="realdata bridge", enable=show_progress):
        x, y, _, _ = subsample_split(raw, SEED_SUBSET + seed_offset + seed, cfg["train_size"], cfg["n_class"])
        if sampling == "epoch_shuffle":
            batches = batch_indices_epoch_shuffle(SEED_BATCH + seed_offset + seed, steps, cfg["train_size"], batch_size)
        elif sampling == "replacement":
            batches = batch_indices(SEED_BATCH + seed_offset + seed, steps, cfg["train_size"], batch_size)
        else:
            raise ValueError(f"Unknown sampling mode: {sampling}")
        w, v = initial_params(SEED_INIT + seed_offset + seed, cfg["hidden"], cfg["dim"], cfg["n_class"], cfg["init_scale"])
        c_curr = noether_potential(w, v)
        for k in range(steps):
            stats = full_dataset_stats(w, v, x, y, lr, batch_size, loss)
            all_pred[seed, k] = stats["predicted_drift"]
            all_noise[seed, k] = stats["noise_term"]
            all_loss[seed, k] = stats["loss"]
            idx = batches[k]
            g_w, g_v = batch_mean_grads(w, v, x[idx], y[idx], loss)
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

    # Per-seed paired statistics: the robust form of the tracking claim.
    n_keep = int(keep.sum())
    seed_rmse_full = np.sqrt(np.mean((seed_cum_drift - seed_cum_pred) ** 2, axis=1))
    seed_rmse_diff = np.sqrt(np.mean((seed_cum_drift - seed_cum_noise) ** 2, axis=1))
    rmse_ratio = seed_rmse_full / seed_rmse_diff
    full_wins = int(np.sum(seed_rmse_full < seed_rmse_diff))
    seed_shortfall = seed_cum_drift[:, -1] / seed_cum_noise[:, -1]

    summary = {
        "ensemble": int(cfg["ensemble"]),
        "ensemble_kept": n_keep,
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
        "seed_rmse_ratio_median": float(np.median(rmse_ratio)),
        "seed_full_wins": full_wins,
        "seed_shortfall_median": float(np.median(seed_shortfall)),
        "seed_shortfall_q25": float(np.percentile(seed_shortfall, 25)),
        "seed_shortfall_q75": float(np.percentile(seed_shortfall, 75)),
    }

    out = out_root / "data" / "realdata" / f"bridge{cfg.get('tag', '')}"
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
        "loss": np.nanmean(all_loss[keep], axis=0),
    }))
    save_npz(out / "arrays.npz", all_drift=all_drift, all_pred=all_pred, all_noise=all_noise,
             all_loss=all_loss, diverged=diverged)
    save_json(out / "meta.json", {**cfg, **summary})
    return {"summary": summary, "series": {
        "steps": np.arange(steps), "cum_drift": cum_drift, "cum_pred": cum_pred, "cum_noise": cum_noise,
        "cum_drift_band": _stderr(seed_cum_drift), "loss": np.nanmean(all_loss[keep], axis=0)}}


def _control_update(w, v, g_w, g_v, lr, u):
    return w - lr * g_w - lr * u * w, v - lr * g_v + lr * u * v


def run_control(cfg: Dict[str, Any], raw: Dict[str, np.ndarray], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    alpha, beta, eps, control_clip = cfg["alpha"], cfg["beta"], cfg["eps"], cfg["control_clip"]
    loss = cfg.get("loss", "squared")
    sigma2 = lr / (2.0 * batch_size)
    methods = ["sgd", "rwbc", "dwc_f"]
    n_m = len(methods)

    C = np.full((ensemble, n_m, steps + 1), np.nan)
    excursion = np.full((ensemble, n_m, steps + 1), np.nan)
    drift_abs = np.full((ensemble, n_m, steps), np.nan)
    diverged = np.zeros((ensemble, n_m), dtype=bool)
    final_train_loss = np.full((ensemble, n_m), np.nan)
    final_test_loss = np.full((ensemble, n_m), np.nan)
    final_test_acc = np.full((ensemble, n_m), np.nan)

    for seed in _iter_progress(range(ensemble), desc="realdata control", enable=show_progress):
        x, y, x_test, y_test = subsample_split(raw, SEED_SUBSET + 500 + seed, cfg["train_size"], cfg["n_class"])
        batches = batch_indices(SEED_BATCH + 500 + seed, steps, cfg["train_size"], batch_size)
        w0, v0 = initial_params(SEED_INIT + 500 + seed, cfg["hidden"], cfg["dim"], cfg["n_class"], cfg["init_scale"])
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
                g_w, g_v, score = batch_grads_and_score(w, v, xb, yb, loss)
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
                train_loss, _ = eval_metrics(w, v, x, y, loss)
                test_loss, test_acc = eval_metrics(w, v, x_test, y_test, loss)
                final_train_loss[seed, m] = train_loss
                final_test_loss[seed, m] = test_loss
                final_test_acc[seed, m] = test_acc

    seed_rows: List[Dict[str, float]] = []
    for seed in range(ensemble):
        for m, method in enumerate(methods):
            seed_rows.append({
                "seed": seed,
                "method": method,
                "diverged": bool(diverged[seed, m]),
                "auc_abs_excursion": float(np.nanmean(excursion[seed, m])),
                "mean_abs_raw_drift": float(np.nanmean(drift_abs[seed, m])),
                "final_train_loss": float(final_train_loss[seed, m]),
                "final_test_loss": float(final_test_loss[seed, m]),
                "final_test_acc": float(final_test_acc[seed, m]),
            })
    seed_df = pd.DataFrame(seed_rows)
    base = seed_df[seed_df["method"] == "sgd"].set_index("seed")
    summary_rows: List[Dict[str, float]] = []
    for method in methods:
        sub = seed_df[seed_df["method"] == method].set_index("seed")
        joined = sub.join(base[["auc_abs_excursion", "mean_abs_raw_drift", "final_train_loss",
                                "final_test_loss", "final_test_acc"]], rsuffix="_sgd")
        summary_rows.append({
            "method": method,
            "alpha": float(alpha) if method != "sgd" else 0.0,
            "divergence_rate": float(sub["diverged"].mean()),
            "paired_auc_abs_excursion_ratio_vs_sgd": float((joined["auc_abs_excursion"] / joined["auc_abs_excursion_sgd"]).mean()),
            "paired_mean_abs_raw_drift_ratio_vs_sgd": float((joined["mean_abs_raw_drift"] / joined["mean_abs_raw_drift_sgd"]).mean()),
            "paired_final_loss_gap_vs_sgd": float((joined["final_train_loss"] - joined["final_train_loss_sgd"]).mean()),
            "paired_final_test_loss_gap_vs_sgd": float((joined["final_test_loss"] - joined["final_test_loss_sgd"]).mean()),
            "paired_final_test_acc_gap_vs_sgd": float((joined["final_test_acc"] - joined["final_test_acc_sgd"]).mean()),
        })
    summary_df = pd.DataFrame(summary_rows)

    out = out_root / "data" / "realdata" / f"control{cfg.get('tag', '')}"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "seed_metrics.csv", seed_df)
    save_dataframe(out / "summary_metrics.csv", summary_df)
    mean_exc = np.nanmean(excursion, axis=0)
    traj_rows: List[Dict[str, float]] = []
    for m, method in enumerate(methods):
        for k in range(steps + 1):
            traj_rows.append({"method": method, "step": int(k), "mean_abs_excursion": float(mean_exc[m, k])})
    save_dataframe(out / "mean_trajectories.csv", pd.DataFrame(traj_rows))
    save_npz(out / "arrays.npz", C=C, excursion=excursion, drift_abs=drift_abs, diverged=diverged,
             final_train_loss=final_train_loss, final_test_loss=final_test_loss, final_test_acc=final_test_acc)
    save_json(out / "meta.json", {**cfg, "methods": methods})
    return {"summary": summary_df, "series": {"steps": np.arange(steps + 1), "methods": methods,
            "mean_excursion": mean_exc, "band_excursion": _stderr(excursion)}}


def run_bridge_depth(cfg: Dict[str, Any], raw: Dict[str, np.ndarray], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    """Exploratory depth transfer: three-layer ReLU network, both per-layer channels."""
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    loss = cfg.get("loss", "squared")
    channels = ("c1", "c2")

    drift = {c: np.full((ensemble, steps), np.nan) for c in channels}
    pred = {c: np.full((ensemble, steps), np.nan) for c in channels}
    noise = {c: np.full((ensemble, steps), np.nan) for c in channels}
    all_loss = np.full((ensemble, steps), np.nan)
    diverged = np.zeros(ensemble, dtype=bool)

    for seed in _iter_progress(range(ensemble), desc="realdata depth", enable=show_progress):
        x, y, _, _ = subsample_split(raw, SEED_SUBSET + 900 + seed, cfg["train_size"], cfg["n_class"])
        batches = batch_indices(SEED_BATCH + 900 + seed, steps, cfg["train_size"], batch_size)
        w1, w2, w3 = initial_params3(SEED_INIT + 900 + seed, cfg["hidden1"], cfg["hidden2"],
                                     cfg["dim"], cfg["n_class"], cfg["init_scales"])
        c_curr = {"c1": noether3(w1, w2), "c2": noether3(w2, w3)}
        for k in range(steps):
            stats = full_dataset_stats3(w1, w2, w3, x, y, lr, batch_size, loss)
            all_loss[seed, k] = stats["loss"]
            for c in channels:
                pred[c][seed, k] = stats[f"{c}_pred"]
                noise[c][seed, k] = stats[f"{c}_noise"]
            idx = batches[k]
            g1, g2, g3 = batch_mean_grads3(w1, w2, w3, x[idx], y[idx], loss)
            w1, w2, w3 = w1 - lr * g1, w2 - lr * g2, w3 - lr * g3
            c_next = {"c1": noether3(w1, w2), "c2": noether3(w2, w3)}
            for c in channels:
                drift[c][seed, k] = (c_next[c] - c_curr[c]) / lr
            c_curr = c_next
            if not (np.isfinite(w1).all() and np.isfinite(w2).all() and np.isfinite(w3).all()):
                diverged[seed] = True
                break

    keep = ~diverged
    summary: Dict[str, Any] = {
        "ensemble": int(ensemble), "ensemble_kept": int(keep.sum()),
        "final_loss_mean": float(np.nanmean(all_loss[keep, -1])),
    }
    series = {"step": np.arange(steps), "loss": np.nanmean(all_loss[keep], axis=0)}
    arrays: Dict[str, np.ndarray] = {"all_loss": all_loss, "diverged": diverged}
    for c in channels:
        cd = np.cumsum(np.nanmean(drift[c][keep], axis=0))
        cp = np.cumsum(np.nanmean(pred[c][keep], axis=0))
        cn = np.cumsum(np.nanmean(noise[c][keep], axis=0))
        sd = np.cumsum(drift[c][keep], axis=1)
        sp = np.cumsum(pred[c][keep], axis=1)
        sn = np.cumsum(noise[c][keep], axis=1)
        rmse_full = np.sqrt(np.mean((sd - sp) ** 2, axis=1))
        rmse_diff = np.sqrt(np.mean((sd - sn) ** 2, axis=1))
        summary.update({
            f"{c}_cumulative_obs": float(cd[-1]),
            f"{c}_cumulative_pred": float(cp[-1]),
            f"{c}_cumulative_noise": float(cn[-1]),
            f"{c}_diffusion_shortfall": float(cd[-1] / cn[-1]) if cn[-1] != 0 else float("nan"),
            f"{c}_cumulative_rel_rmse_total": _rel_rmse(cd, cp),
            f"{c}_cumulative_rel_rmse_diffusion": _rel_rmse(cd, cn),
            f"{c}_cumulative_corr_total": float(np.corrcoef(cd, cp)[0, 1]),
            f"{c}_seed_rmse_ratio_median": float(np.median(rmse_full / rmse_diff)),
            f"{c}_seed_full_wins": int(np.sum(rmse_full < rmse_diff)),
        })
        series.update({f"{c}_cum_obs": cd, f"{c}_cum_pred": cp, f"{c}_cum_noise": cn})
        arrays.update({f"{c}_drift": drift[c], f"{c}_pred": pred[c], f"{c}_noise": noise[c]})

    out = out_root / "data" / "realdata" / f"bridge{cfg.get('tag', '')}"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "series.csv", pd.DataFrame(series))
    save_npz(out / "arrays.npz", **arrays)
    save_json(out / "meta.json", {**cfg, **summary})
    return {"summary": summary}
