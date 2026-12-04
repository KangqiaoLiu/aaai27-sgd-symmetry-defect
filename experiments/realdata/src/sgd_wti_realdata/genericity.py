"""Genericity of the near-cancellation regime on Fashion-MNIST, and controller
ablations that separate the theory level of the rWBC failure from estimator
noise.

Sweep lane: the squared-loss bridge protocol is repeated over a grid of
learning rate, hidden width, and initialization scale.  For each configuration
the lane records the cumulative noise-trace and squared-gradient contributions
and the cancellation index

    kappa = |cum_noise + cum_grad| / (|cum_noise| + |cum_grad|)  in [0, 1],

which is small when the two contributions nearly cancel (the regime in which
the noise-only diffusion term predicts a drift the network does not have) and
close to one when a single contribution dominates.

Ablation lane: the paired control protocol is rerun with two additional rWBC
variants -- an oracle variant whose score is the exact full-dataset noise
trace at the visited state (removing mini-batch estimation noise entirely)
and a no-smoothing variant (EMA disabled).  If the excursion amplification
near the balance point persists under the oracle score, the failure is a
property of the noise-only theory level, not of score estimation.
"""
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .benchmarks import (
    batch_grads_and_score,
    batch_indices,
    batch_mean_grads,
    eval_metrics,
    full_dataset_stats,
    initial_params,
    noether_potential,
    orbit_norm_sq,
    subsample_split,
)
from .experiments import SEED_BATCH, SEED_INIT, SEED_SUBSET, _diverged, _iter_progress
from .io_utils import save_dataframe, save_json


def _genericity_grid(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The (lr, hidden, init_scale) grid shared by run_genericity_sweep (final
    regime) and run_genericity_init (initial-state regime), so the two lanes
    are guaranteed to compare the same 11 configurations."""
    grid: List[Dict[str, Any]] = []
    for lr in cfg["lr_grid"]:
        grid.append({"lr": lr, "hidden": cfg["hidden"], "init_scale": cfg["init_scale"]})
    for hidden in cfg["hidden_grid"]:
        for init_scale in cfg["init_grid"]:
            if hidden == cfg["hidden"] and init_scale == cfg["init_scale"]:
                continue
            grid.append({"lr": cfg["lr"], "hidden": hidden, "init_scale": init_scale})
    return grid


def classify_regime(cancellation_index: float, noise_mean: float, grad_mean: float) -> str:
    """Same regime rule used for the manuscript's genericity table (near
    balance if the cancellation index is below 0.3, else whichever of the
    noise-trace / squared-gradient contributions dominates the other by more
    than 3x, else mixed)."""
    if cancellation_index < 0.3:
        return "near balance"
    if abs(noise_mean) > 3 * abs(grad_mean):
        return "noise dominated"
    if abs(grad_mean) > 3 * abs(noise_mean):
        return "gradient dominated"
    return "mixed"


def run_genericity_sweep(cfg: Dict[str, Any], raw, out_root: Path, show_progress: bool = True) -> pd.DataFrame:
    """Bridge statistics across a (lr, hidden, init_scale) grid."""
    base = dict(cfg)
    grid = _genericity_grid(cfg)

    rows: List[Dict[str, float]] = []
    for gi, g in enumerate(_iter_progress(grid, desc="genericity grid", enable=show_progress)):
        steps, ensemble, batch_size = cfg["steps"], cfg["ensemble"], cfg["batch_size"]
        lr = g["lr"]
        drift = np.full((ensemble, steps), np.nan)
        noise = np.full((ensemble, steps), np.nan)
        grad = np.full((ensemble, steps), np.nan)
        pred = np.full((ensemble, steps), np.nan)
        final_loss = np.full(ensemble, np.nan)
        for seed in range(ensemble):
            x, y, _, _ = subsample_split(raw, SEED_SUBSET + seed, cfg["train_size"], cfg["n_class"])
            batches = batch_indices(SEED_BATCH + seed, steps, cfg["train_size"], batch_size)
            w, v = initial_params(SEED_INIT + seed, g["hidden"], cfg["dim"], cfg["n_class"], g["init_scale"])
            c_curr = noether_potential(w, v)
            for k in range(steps):
                stats = full_dataset_stats(w, v, x, y, lr, batch_size)
                noise[seed, k] = stats["noise_term"]
                grad[seed, k] = stats["grad_sq_correction"]
                pred[seed, k] = stats["predicted_drift"]
                idx = batches[k]
                g_w, g_v = batch_mean_grads(w, v, x[idx], y[idx])
                w, v = w - lr * g_w, v - lr * g_v
                c_next = noether_potential(w, v)
                drift[seed, k] = (c_next - c_curr) / lr
                c_curr = c_next
                if _diverged(w, v, cfg["divergence_threshold"]):
                    break
            final_loss[seed] = stats["loss"]
        cum_obs = drift.cumsum(axis=1)[:, -1]
        cum_noise = noise.cumsum(axis=1)[:, -1]
        cum_grad = grad.cumsum(axis=1)[:, -1]
        n = ensemble
        kappa = abs(cum_noise.mean() + cum_grad.mean()) / (abs(cum_noise.mean()) + abs(cum_grad.mean()))
        rows.append({
            "lr": lr, "hidden": g["hidden"], "init_scale": g["init_scale"],
            "cum_obs_mean": float(cum_obs.mean()),
            "cum_obs_t": float(cum_obs.mean() / (cum_obs.std(ddof=1) / np.sqrt(n))),
            "cum_noise_mean": float(cum_noise.mean()),
            "cum_noise_t": float(cum_noise.mean() / (cum_noise.std(ddof=1) / np.sqrt(n))),
            "cum_grad_mean": float(cum_grad.mean()),
            "cancellation_index": float(kappa),
            "noise_grad_sign_opposed": bool(np.sign(cum_noise.mean()) != np.sign(cum_grad.mean())),
            "final_loss_mean": float(np.nanmean(final_loss)),
            "ensemble": n,
        })
    df = pd.DataFrame(rows)
    out = out_root / "data" / "realdata" / "genericity"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "grid.csv", df)
    save_json(out / "meta.json", {**{k: v for k, v in cfg.items()}, "n_configs": len(rows)})
    return df


def run_genericity_init(cfg: Dict[str, Any], raw, out_root: Path, show_progress: bool = True) -> pd.DataFrame:
    """Regime-predictability check: evaluate the noise-trace and squared-
    gradient drift contributions at the INITIAL state (step 0, before any
    SGD update) for every configuration in the genericity grid, classify the
    predicted initial regime with the same rule used for the observed final
    regime, and compare against the final regime recorded by
    run_genericity_sweep (data/realdata/genericity/grid.csv). This answers
    whether the regime a configuration lands in is forecastable from
    initialization alone, or only observable after training.
    """
    grid = _genericity_grid(cfg)
    ensemble = cfg["ensemble"]
    rows: List[Dict[str, float]] = []
    for g in _iter_progress(grid, desc="genericity init", enable=show_progress):
        noise0 = np.full(ensemble, np.nan)
        grad0 = np.full(ensemble, np.nan)
        for seed in range(ensemble):
            x, y, _, _ = subsample_split(raw, SEED_SUBSET + seed, cfg["train_size"], cfg["n_class"])
            w, v = initial_params(SEED_INIT + seed, g["hidden"], cfg["dim"], cfg["n_class"], g["init_scale"])
            stats = full_dataset_stats(w, v, x, y, g["lr"], cfg["batch_size"])
            noise0[seed] = stats["noise_term"]
            grad0[seed] = stats["grad_sq_correction"]
        noise_mean = float(noise0.mean())
        grad_mean = float(grad0.mean())
        kappa0 = abs(noise_mean + grad_mean) / (abs(noise_mean) + abs(grad_mean))
        rows.append({
            "lr": g["lr"], "hidden": g["hidden"], "init_scale": g["init_scale"],
            "init_noise_mean": noise_mean,
            "init_grad_mean": grad_mean,
            "init_cancellation_index": float(kappa0),
            "init_regime": classify_regime(kappa0, noise_mean, grad_mean),
            "ensemble": ensemble,
        })
    df = pd.DataFrame(rows)

    final = pd.read_csv(out_root / "data" / "realdata" / "genericity" / "grid.csv")
    final["final_regime"] = [
        classify_regime(r.cancellation_index, r.cum_noise_mean, r.cum_grad_mean)
        for r in final.itertuples()
    ]
    merged = df.merge(final[["lr", "hidden", "init_scale", "final_regime"]], on=["lr", "hidden", "init_scale"])
    merged["correct"] = merged["init_regime"] == merged["final_regime"]

    out = out_root / "data" / "realdata" / "genericity_init"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "grid_init.csv", merged)
    save_json(out / "meta.json", {
        **{k: v for k, v in cfg.items()},
        "n_configs": len(merged),
        "n_correct": int(merged["correct"].sum()),
    })
    return merged


def run_control_ablation(cfg: Dict[str, Any], raw, out_root: Path, show_progress: bool = True) -> pd.DataFrame:
    """Paired SGD / rWBC / rWBC-oracle / rWBC-noEMA comparison.

    rwbc:        mini-batch ddof=1 noise-trace score with EMA (paper variant).
    rwbc_oracle: exact full-dataset population noise trace at the visited
                 state, no estimation noise, same gain/normalization.
    rwbc_noema:  mini-batch score without smoothing (beta = 0).
    """
    steps, ensemble, lr, batch_size = cfg["steps"], cfg["ensemble"], cfg["lr"], cfg["batch_size"]
    alpha, beta, eps, control_clip = cfg["alpha"], cfg["beta"], cfg["eps"], cfg["control_clip"]
    sigma2 = lr / (2.0 * batch_size)
    methods = ["sgd", "rwbc", "rwbc_oracle", "rwbc_noema"]
    n_m = len(methods)

    excursion = np.full((ensemble, n_m, steps + 1), np.nan)
    final_train_loss = np.full((ensemble, n_m), np.nan)
    diverged = np.zeros((ensemble, n_m), dtype=bool)

    for seed in _iter_progress(range(ensemble), desc="control ablation", enable=show_progress):
        x, y, _, _ = subsample_split(raw, SEED_SUBSET + 500 + seed, cfg["train_size"], cfg["n_class"])
        batches = batch_indices(SEED_BATCH + 500 + seed, steps, cfg["train_size"], batch_size)
        w0, v0 = initial_params(SEED_INIT + 500 + seed, cfg["hidden"], cfg["dim"], cfg["n_class"], cfg["init_scale"])
        c0 = noether_potential(w0, v0)
        for m, method in enumerate(methods):
            w, v = w0.copy(), v0.copy()
            ema_score = 0.0
            excursion[seed, m, 0] = 0.0
            for k in range(steps):
                idx = batches[k]
                g_w, g_v, score = batch_grads_and_score(w, v, x[idx], y[idx])
                if method == "rwbc_oracle":
                    stats = full_dataset_stats(w, v, x, y, lr, batch_size)
                    score_used = stats["score"]
                elif method == "rwbc_noema":
                    score_used = score
                else:
                    ema_score = beta * ema_score + (1.0 - beta) * score
                    score_used = ema_score
                g_norm_sq = orbit_norm_sq(w, v)
                if method == "sgd":
                    u = 0.0
                else:
                    u = float(np.clip(alpha * sigma2 * score_used / (g_norm_sq + eps), -control_clip, control_clip))
                w = w - lr * g_w - lr * u * w
                v = v - lr * g_v + lr * u * v
                excursion[seed, m, k + 1] = abs(noether_potential(w, v) - c0)
                if _diverged(w, v, cfg["divergence_threshold"]):
                    diverged[seed, m] = True
                    break
            if not diverged[seed, m]:
                final_train_loss[seed, m], _ = eval_metrics(w, v, x, y)

    rows: List[Dict[str, float]] = []
    auc = np.nanmean(excursion, axis=2)  # (ensemble, n_m)
    for m, method in enumerate(methods):
        ratio = auc[:, m] / auc[:, 0]
        rows.append({
            "method": method,
            "paired_auc_abs_excursion_ratio_vs_sgd": float(np.nanmean(ratio)),
            "worse_than_sgd_seeds": int(np.nansum(ratio > 1.0)),
            "better_than_sgd_seeds": int(np.nansum(ratio < 1.0)),
            "paired_final_loss_gap_vs_sgd": float(np.nanmean(final_train_loss[:, m] - final_train_loss[:, 0])),
            "divergence_rate": float(diverged[:, m].mean()),
            "ensemble": int(ensemble),
        })
    df = pd.DataFrame(rows)
    out = out_root / "data" / "realdata" / "control_ablation"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "summary_metrics.csv", df)
    np.savez_compressed(out / "arrays.npz", excursion=excursion, final_train_loss=final_train_loss,
                        diverged=diverged)
    save_json(out / "meta.json", {**cfg, "methods": methods})
    return df
