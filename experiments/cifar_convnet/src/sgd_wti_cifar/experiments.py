from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd

from .benchmarks import (
    batch_grads_and_score,
    batch_indices,
    batch_mean_grads,
    eval_metrics,
    full_dataset_stats,
    initial_params,
    loss_value,
    noether,
    subsample_split,
)
from .io_utils import save_dataframe, save_json, save_npz

# Seed families are disjoint from every other package in this repository.
SEED_SUBSET, SEED_BATCH, SEED_INIT = 95000, 96000, 97000


def _iter_progress(iterable: Iterable, desc: str, enable: bool):
    if enable:
        from tqdm.auto import tqdm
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


def _finite(*ws) -> bool:
    import torch
    return all(bool(torch.isfinite(w).all()) for w in ws)


def run_bridge(cfg: Dict[str, Any], raw, out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    channels = ("c1", "c2")

    drift = {c: np.full((ensemble, steps), np.nan) for c in channels}
    pred = {c: np.full((ensemble, steps), np.nan) for c in channels}
    noise = {c: np.full((ensemble, steps), np.nan) for c in channels}
    all_loss = np.full((ensemble, steps), np.nan)
    # Per-seed max absolute identity residual and per-seed signal scale: the
    # shipped ratio is max_k |d_k - ident_k| / max_k |ident_k|, which stays
    # meaningful when the per-batch identity value crosses zero mid-training.
    identity_abs_resid = np.zeros(ensemble)
    identity_scale = np.zeros(ensemble)
    diverged = np.zeros(ensemble, dtype=bool)

    for seed in _iter_progress(range(ensemble), desc="cifar bridge", enable=show_progress):
        x, y, _, _ = subsample_split(raw, SEED_SUBSET + seed, cfg["train_size"], cfg["n_class"])
        batches = batch_indices(SEED_BATCH + seed, steps, cfg["train_size"], batch_size)
        w1, w2, w3 = initial_params(SEED_INIT + seed, cfg["c1"], cfg["c2"], cfg["n_class"], cfg["init_scales"])
        c_curr = {"c1": noether(w1, w2), "c2": noether(w2, w3)}
        for k in range(steps):
            stats = full_dataset_stats(w1, w2, w3, x, y, lr, batch_size)
            all_loss[seed, k] = stats["loss"]
            for c in channels:
                pred[c][seed, k] = stats[f"{c}_pred"]
                noise[c][seed, k] = stats[f"{c}_noise"]
            idx = batches[k]
            g1, g2, g3 = batch_mean_grads(w1, w2, w3, x[idx], y[idx])
            # Exact per-batch drift identity (per-sample orthogonality):
            # Delta C_i / eta = (eta/2)(||g_up,B||^2 - ||g_down,B||^2).
            n1 = float((g1 * g1).sum())
            n2 = float((g2 * g2).sum())
            n3 = float((g3 * g3).sum())
            w1, w2, w3 = w1 - lr * g1, w2 - lr * g2, w3 - lr * g3
            c_next = {"c1": noether(w1, w2), "c2": noether(w2, w3)}
            for c, ident in (("c1", 0.5 * lr * (n1 - n2)), ("c2", 0.5 * lr * (n2 - n3))):
                d = (c_next[c] - c_curr[c]) / lr
                drift[c][seed, k] = d
                identity_abs_resid[seed] = max(identity_abs_resid[seed], abs(d - ident))
                identity_scale[seed] = max(identity_scale[seed], abs(ident))
            c_curr = c_next
            if not _finite(w1, w2, w3):
                diverged[seed] = True
                break

    keep = ~diverged
    summary: Dict[str, Any] = {
        "ensemble": int(ensemble), "ensemble_kept": int(keep.sum()),
        "divergence_count": int(diverged.sum()),
        "final_loss_mean": float(np.nanmean(all_loss[keep, -1])),
        "identity_resid_max": float(np.max(identity_abs_resid / np.maximum(identity_scale, 1.0e-300))),
    }
    series = {"step": np.arange(steps), "loss": np.nanmean(all_loss[keep], axis=0)}
    arrays: Dict[str, np.ndarray] = {"all_loss": all_loss, "diverged": diverged,
                                     "identity_abs_resid": identity_abs_resid,
                                     "identity_scale": identity_scale}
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
            f"{c}_cumulative_rel_rmse_total": _rel_rmse(cd, cp),
            f"{c}_cumulative_rel_rmse_diffusion": _rel_rmse(cd, cn),
            f"{c}_cumulative_corr_total": float(np.corrcoef(cd, cp)[0, 1]),
            f"{c}_seed_rmse_ratio_median": float(np.median(rmse_full / rmse_diff)),
            f"{c}_seed_full_wins": int(np.sum(rmse_full < rmse_diff)),
            f"{c}_obs_end_t": float(sd[:, -1].mean() / (sd[:, -1].std(ddof=1) / np.sqrt(keep.sum()))),
            f"{c}_noise_end_t": float(sn[:, -1].mean() / (sn[:, -1].std(ddof=1) / np.sqrt(keep.sum()))),
        })
        series.update({f"{c}_cum_obs": cd, f"{c}_cum_pred": cp, f"{c}_cum_noise": cn,
                       f"{c}_cum_obs_band": _stderr(sd)})
        arrays.update({f"{c}_drift": drift[c], f"{c}_pred": pred[c], f"{c}_noise": noise[c]})

    out = out_root / "data" / "cifar_convnet" / f"bridge{cfg.get('tag', '')}"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "series.csv", pd.DataFrame(series))
    save_npz(out / "arrays.npz", **arrays)
    save_json(out / "meta.json", {**cfg, **summary})
    return {"summary": summary, "series": series}


def run_control(cfg: Dict[str, Any], raw, out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    """Paired SGD / rWBC / DWC-F comparison on the conv-interface channel C1,
    mirroring the Fashion-MNIST control protocol."""
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    alpha, beta, eps, control_clip = cfg["alpha"], cfg["beta"], cfg["eps"], cfg["control_clip"]
    sigma2 = lr / (2.0 * batch_size)
    methods = ["sgd", "rwbc", "dwc_f"]
    n_m = len(methods)

    C = np.full((ensemble, n_m, steps + 1), np.nan)
    excursion = np.full((ensemble, n_m, steps + 1), np.nan)
    diverged = np.zeros((ensemble, n_m), dtype=bool)
    final_train_loss = np.full((ensemble, n_m), np.nan)
    final_test_loss = np.full((ensemble, n_m), np.nan)
    final_test_acc = np.full((ensemble, n_m), np.nan)

    for seed in _iter_progress(range(ensemble), desc="cifar control", enable=show_progress):
        x, y, x_test, y_test = subsample_split(raw, SEED_SUBSET + 500 + seed, cfg["train_size"], cfg["n_class"])
        batches = batch_indices(SEED_BATCH + 500 + seed, steps, cfg["train_size"], batch_size)
        w1_0, w2_0, w3_0 = initial_params(SEED_INIT + 500 + seed, cfg["c1"], cfg["c2"], cfg["n_class"], cfg["init_scales"])
        c0 = noether(w1_0, w2_0)
        for m, method in enumerate(methods):
            w1, w2, w3 = w1_0.clone(), w2_0.clone(), w3_0.clone()
            ema_score = 0.0
            ema_drift = 0.0
            C[seed, m, 0] = c0
            excursion[seed, m, 0] = 0.0
            for k in range(steps):
                idx = batches[k]
                g1, g2, g3, score = batch_grads_and_score(w1, w2, w3, x[idx], y[idx])
                ema_score = beta * ema_score + (1.0 - beta) * score
                c_curr = noether(w1, w2)
                # Exact per-batch drift identity for the measured control signal.
                d_meas = 0.5 * lr * (float((g1 * g1).sum()) - float((g2 * g2).sum()))
                ema_drift = beta * ema_drift + (1.0 - beta) * d_meas
                g_norm_sq = float((w1 * w1).sum()) + float((w2 * w2).sum())
                if method == "sgd":
                    u = 0.0
                elif method == "rwbc":
                    u = float(np.clip(alpha * sigma2 * ema_score / (g_norm_sq + eps), -control_clip, control_clip))
                else:  # dwc_f
                    u = float(np.clip(alpha * ema_drift / (g_norm_sq + eps), -control_clip, control_clip))
                w1 = w1 - lr * g1 - lr * u * w1
                w2 = w2 - lr * g2 + lr * u * w2
                w3 = w3 - lr * g3
                c_next = noether(w1, w2)
                C[seed, m, k + 1] = c_next
                excursion[seed, m, k + 1] = abs(c_next - c0)
                if not _finite(w1, w2, w3):
                    diverged[seed, m] = True
                    break
            if not diverged[seed, m]:
                final_train_loss[seed, m], _ = eval_metrics(w1, w2, w3, x, y)
                final_test_loss[seed, m], final_test_acc[seed, m] = eval_metrics(w1, w2, w3, x_test, y_test)

    seed_rows: List[Dict[str, float]] = []
    for seed in range(ensemble):
        for m, method in enumerate(methods):
            seed_rows.append({
                "seed": seed,
                "method": method,
                "diverged": bool(diverged[seed, m]),
                "auc_abs_excursion": float(np.nanmean(excursion[seed, m])),
                "final_train_loss": float(final_train_loss[seed, m]),
                "final_test_loss": float(final_test_loss[seed, m]),
                "final_test_acc": float(final_test_acc[seed, m]),
            })
    seed_df = pd.DataFrame(seed_rows)
    base = seed_df[seed_df["method"] == "sgd"].set_index("seed")
    summary_rows: List[Dict[str, float]] = []
    for method in methods:
        sub = seed_df[seed_df["method"] == method].set_index("seed")
        joined = sub.join(base[["auc_abs_excursion", "final_train_loss", "final_test_loss",
                                "final_test_acc"]], rsuffix="_sgd")
        summary_rows.append({
            "method": method,
            "alpha": float(alpha) if method != "sgd" else 0.0,
            "divergence_rate": float(sub["diverged"].mean()),
            "paired_auc_abs_excursion_ratio_vs_sgd": float((joined["auc_abs_excursion"] / joined["auc_abs_excursion_sgd"]).mean()),
            "paired_final_loss_gap_vs_sgd": float((joined["final_train_loss"] - joined["final_train_loss_sgd"]).mean()),
            "paired_final_test_acc_gap_vs_sgd": float((joined["final_test_acc"] - joined["final_test_acc_sgd"]).mean()),
            "worse_than_sgd_seeds": int((joined["auc_abs_excursion"] > joined["auc_abs_excursion_sgd"]).sum()),
            "better_than_sgd_seeds": int((joined["auc_abs_excursion"] < joined["auc_abs_excursion_sgd"]).sum()),
        })
    summary_df = pd.DataFrame(summary_rows)

    out = out_root / "data" / "cifar_convnet" / f"control{cfg.get('tag', '')}"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "seed_metrics.csv", seed_df)
    save_dataframe(out / "summary_metrics.csv", summary_df)
    mean_exc = np.nanmean(excursion, axis=0)
    save_npz(out / "arrays.npz", C=C, excursion=excursion, diverged=diverged,
             final_train_loss=final_train_loss, final_test_loss=final_test_loss,
             final_test_acc=final_test_acc)
    save_json(out / "meta.json", {**cfg, "methods": methods})
    return {"summary": summary_df, "series": {"steps": np.arange(steps + 1), "methods": methods,
            "mean_excursion": mean_exc, "band_excursion": _stderr(excursion)}}
