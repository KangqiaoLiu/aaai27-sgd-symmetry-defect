from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .benchmarks import (
    apply_exact_rescaling,
    batch_indices,
    fixed_dataset,
    full_dataset_score,
    full_loss,
    initial_two_block,
    minibatch_score_from_grads,
    minibatch_two_block_gradients,
    noether_potential,
    observable_sensitivity,
    ordinary_observable,
    orbit_norm,
    sigma2_from_lr_batch,
    single_target,
)
from .controllers import (
    METHOD_DWC_A,
    METHOD_DWC_F,
    METHOD_DWC_F_IND,
    METHOD_DWC_O,
    METHOD_RWBC,
    METHOD_SGD,
    dwc_a_scalar_control,
    dwc_f_scalar_control,
    dwc_o_scalar_control,
    rwbc_scalar_control,
)
from .io_utils import save_dataframe, save_json, save_npz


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


def _method_label(family: str, alpha: float) -> str:
    if family == METHOD_SGD:
        return METHOD_SGD
    return f"{family}_a{alpha:.2f}"


def _method_specs(controller_families: List[str], alpha_grid: List[float]) -> List[Dict[str, Any]]:
    specs = [{"family": METHOD_SGD, "alpha": 0.0, "label": METHOD_SGD}]
    for family in controller_families:
        if family == METHOD_SGD:
            continue
        for alpha in alpha_grid:
            specs.append({"family": family, "alpha": float(alpha), "label": _method_label(family, float(alpha))})
    return specs


def _selected_labels(method_specs: List[Dict[str, Any]], trajectory_alpha: float) -> List[str]:
    labels = [METHOD_SGD]
    for family in (METHOD_RWBC, METHOD_DWC_F, METHOD_DWC_O, METHOD_DWC_A):
        for spec in method_specs:
            if spec["family"] == family and abs(spec["alpha"] - trajectory_alpha) < 1.0e-12:
                labels.append(spec["label"])
                break
    return labels


def _update_two_block(a: np.ndarray, b: np.ndarray, ga_bar: np.ndarray, gb_bar: np.ndarray, lr: float, control_scalar: float) -> tuple[np.ndarray, np.ndarray]:
    a_next = a - lr * ga_bar - lr * control_scalar * a
    b_next = b - lr * gb_bar + lr * control_scalar * b
    return a_next, b_next


def _hypothetical_sgd_step(a: np.ndarray, b: np.ndarray, ga_bar: np.ndarray, gb_bar: np.ndarray, lr: float) -> tuple[np.ndarray, np.ndarray]:
    return a - lr * ga_bar, b - lr * gb_bar


def run_dwc_family_protocol(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    dim = int(cfg["dim"])
    steps = int(cfg["steps"])
    batch_size = int(cfg["batch_size"])
    lr = float(cfg["lr"])
    ensemble = int(cfg["ensemble"])
    beta = float(cfg["beta"])
    eps = float(cfg["eps"])
    sensitivity_floor = float(cfg["sensitivity_floor"])
    adaptive_gain_cap = float(cfg["adaptive_gain_cap"])
    control_clip = float(cfg["control_clip"])
    eval_interval = int(cfg["eval_interval"])
    divergence_threshold = float(cfg["divergence_threshold"])
    orbit_rho_init = float(cfg["orbit_rho_init"])
    alpha_grid = [float(a) for a in cfg["alpha_grid"]]
    controller_families = [str(x) for x in cfg["controller_families"]]
    method_specs = _method_specs(controller_families, alpha_grid)
    methods = [spec["label"] for spec in method_specs]
    selected_labels = _selected_labels(method_specs, float(cfg["trajectory_alpha"]))
    n_methods = len(methods)
    sigma2 = sigma2_from_lr_batch(lr, batch_size)
    target = single_target(dim, float(cfg["target_scale"]))

    eval_steps = np.arange(0, steps + 1, eval_interval)
    if eval_steps[-1] != steps:
        eval_steps = np.append(eval_steps, steps)
    n_eval = len(eval_steps)
    eval_set = set(int(x) for x in eval_steps)

    C = np.zeros((ensemble, n_methods, steps + 1), dtype=float)
    H = np.zeros((ensemble, n_methods, steps + 1), dtype=float)
    abs_excursion = np.zeros((ensemble, n_methods, steps + 1), dtype=float)
    raw_drift_abs = np.zeros((ensemble, n_methods, steps), dtype=float)
    raw_obs_defect_abs = np.zeros((ensemble, n_methods, steps), dtype=float)
    control_scalar = np.zeros((ensemble, n_methods, steps), dtype=float)
    control_vector_norm = np.zeros((ensemble, n_methods, steps), dtype=float)
    grad_norm = np.zeros((ensemble, n_methods, steps), dtype=float)
    score_batch = np.zeros((ensemble, n_methods, steps), dtype=float)
    score_ema = np.zeros((ensemble, n_methods, steps), dtype=float)
    defect_c_rate = np.zeros((ensemble, n_methods, steps), dtype=float)
    defect_c_rate_ema = np.zeros((ensemble, n_methods, steps), dtype=float)
    defect_h_rate = np.zeros((ensemble, n_methods, steps), dtype=float)
    defect_h_rate_ema = np.zeros((ensemble, n_methods, steps), dtype=float)
    orbit_norm_sq = np.zeros((ensemble, n_methods, steps + 1), dtype=float)
    full_loss_eval = np.zeros((ensemble, n_methods, n_eval), dtype=float)
    full_score_eval = np.zeros((ensemble, n_methods, n_eval), dtype=float)
    runtime_sec = np.zeros((ensemble, n_methods), dtype=float)
    diverged = np.zeros((ensemble, n_methods), dtype=bool)

    seed_rows: List[Dict[str, float]] = []

    for seed in _iter_progress(range(ensemble), desc="sec6 dwc", enable=show_progress):
        x, y = fixed_dataset(31000 + seed, int(cfg["train_size"]), dim, target)
        batches = batch_indices(32000 + seed, steps, int(cfg["train_size"]), batch_size)
        # Independent mini-batch stream used only by dwc_f_ind to measure the drift
        # signal on a batch disjoint from the one that drives the step.
        ind_batches = batch_indices(34000 + seed, steps, int(cfg["train_size"]), batch_size)
        a0, b0 = initial_two_block(33000 + seed, dim, float(cfg["init_scale"]))
        a0, b0 = apply_exact_rescaling(a0, b0, orbit_rho_init)
        c_initial = noether_potential(a0, b0)
        h_initial = ordinary_observable(a0, b0)

        for m, spec in enumerate(method_specs):
            family = spec["family"]
            alpha = float(spec["alpha"])
            method = spec["label"]
            a = a0.copy()
            b = b0.copy()
            ema_score = 0.0
            ema_defect_c = 0.0
            ema_defect_c_ind = 0.0
            ema_defect_h = 0.0
            ema_abs_defect_c = 0.0
            C[seed, m, 0] = c_initial
            H[seed, m, 0] = h_initial
            abs_excursion[seed, m, 0] = 0.0
            orbit_norm_sq[seed, m, 0] = orbit_norm(a, b)
            eval_idx = 0
            full_loss_eval[seed, m, eval_idx] = full_loss(a, b, x, y)
            full_score_eval[seed, m, eval_idx] = full_dataset_score(a, b, x, y)
            eval_idx += 1
            t0 = time.perf_counter()

            for k in range(steps):
                idx = batches[k]
                xb, yb = x[idx], y[idx]
                g_a, g_b, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
                batch_stats = minibatch_score_from_grads(g_a, g_b)
                score = float(batch_stats["score"])
                ema_score = beta * ema_score + (1.0 - beta) * score

                a_sgd, b_sgd = _hypothetical_sgd_step(a, b, ga_bar, gb_bar, lr)
                c_curr = noether_potential(a, b)
                c_sgd = noether_potential(a_sgd, b_sgd)
                h_curr = ordinary_observable(a, b)
                h_sgd = ordinary_observable(a_sgd, b_sgd)
                defect_c = float((c_sgd - c_curr) / lr)
                defect_h = float((h_sgd - h_curr) / lr)
                ema_defect_c = beta * ema_defect_c + (1.0 - beta) * defect_c
                ema_defect_h = beta * ema_defect_h + (1.0 - beta) * defect_h
                ema_abs_defect_c = beta * ema_abs_defect_c + (1.0 - beta) * abs(defect_c)

                orbit_sq = orbit_norm(a, b)
                sens_h = observable_sensitivity(a, b)
                if family == METHOD_SGD:
                    u = 0.0
                elif family == METHOD_RWBC:
                    u = rwbc_scalar_control(ema_score, orbit_sq, sigma2, alpha, eps, control_clip)
                elif family == METHOD_DWC_F:
                    u = dwc_f_scalar_control(ema_defect_c, orbit_sq, alpha, eps, control_clip)
                elif family == METHOD_DWC_F_IND:
                    ind_idx = ind_batches[k]
                    _, _, ga_ind, gb_ind = minibatch_two_block_gradients(a, b, x[ind_idx], y[ind_idx])
                    a_ind, b_ind = _hypothetical_sgd_step(a, b, ga_ind, gb_ind, lr)
                    defect_c_ind = float((noether_potential(a_ind, b_ind) - c_curr) / lr)
                    ema_defect_c_ind = beta * ema_defect_c_ind + (1.0 - beta) * defect_c_ind
                    u = dwc_f_scalar_control(ema_defect_c_ind, orbit_sq, alpha, eps, control_clip)
                elif family == METHOD_DWC_O:
                    u = dwc_o_scalar_control(ema_defect_h, sens_h, alpha, sensitivity_floor, control_clip)
                elif family == METHOD_DWC_A:
                    u = dwc_a_scalar_control(defect_c, ema_abs_defect_c, orbit_sq, alpha, adaptive_gain_cap, eps, control_clip)
                else:
                    raise ValueError(f"Unknown family: {family}")

                score_batch[seed, m, k] = score
                score_ema[seed, m, k] = ema_score
                defect_c_rate[seed, m, k] = defect_c
                defect_h_rate[seed, m, k] = defect_h
                defect_c_rate_ema[seed, m, k] = ema_defect_c
                defect_h_rate_ema[seed, m, k] = ema_defect_h
                grad_norm[seed, m, k] = float(np.sqrt(np.dot(ga_bar, ga_bar) + np.dot(gb_bar, gb_bar)))
                control_scalar[seed, m, k] = u
                control_vector_norm[seed, m, k] = float(abs(u) * np.sqrt(orbit_sq))

                a, b = _update_two_block(a, b, ga_bar, gb_bar, lr, u)
                c_next = noether_potential(a, b)
                h_next = ordinary_observable(a, b)
                C[seed, m, k + 1] = c_next
                H[seed, m, k + 1] = h_next
                abs_excursion[seed, m, k + 1] = abs(c_next - c_initial)
                raw_drift_abs[seed, m, k] = abs((c_next - c_curr) / lr)
                raw_obs_defect_abs[seed, m, k] = abs((h_next - h_curr) / lr)
                orbit_norm_sq[seed, m, k + 1] = orbit_norm(a, b)

                if (not np.isfinite(a).all()) or (not np.isfinite(b).all()) or orbit_norm_sq[seed, m, k + 1] > divergence_threshold:
                    diverged[seed, m] = True
                    C[seed, m, k + 1 :] = np.nan
                    H[seed, m, k + 1 :] = np.nan
                    abs_excursion[seed, m, k + 1 :] = np.nan
                    raw_drift_abs[seed, m, k + 1 :] = np.nan
                    raw_obs_defect_abs[seed, m, k + 1 :] = np.nan
                    orbit_norm_sq[seed, m, k + 1 :] = np.nan
                    control_scalar[seed, m, k + 1 :] = np.nan
                    control_vector_norm[seed, m, k + 1 :] = np.nan
                    grad_norm[seed, m, k + 1 :] = np.nan
                    score_batch[seed, m, k + 1 :] = np.nan
                    score_ema[seed, m, k + 1 :] = np.nan
                    defect_c_rate[seed, m, k + 1 :] = np.nan
                    defect_h_rate[seed, m, k + 1 :] = np.nan
                    defect_c_rate_ema[seed, m, k + 1 :] = np.nan
                    defect_h_rate_ema[seed, m, k + 1 :] = np.nan
                    full_loss_eval[seed, m, eval_idx:] = np.nan
                    full_score_eval[seed, m, eval_idx:] = np.nan
                    break

                if (k + 1) in eval_set:
                    full_loss_eval[seed, m, eval_idx] = full_loss(a, b, x, y)
                    full_score_eval[seed, m, eval_idx] = full_dataset_score(a, b, x, y)
                    eval_idx += 1

            runtime_sec[seed, m] = time.perf_counter() - t0
            seed_rows.append({
                "seed": int(seed),
                "method": method,
                "family": family,
                "alpha": float(alpha),
                "dataset_seed": int(31000 + seed),
                "batch_seed": int(32000 + seed),
                "init_seed": int(33000 + seed),
                "diverged": bool(diverged[seed, m]),
                "runtime_sec": float(runtime_sec[seed, m]),
                "initial_C": float(c_initial),
                "final_C": float(np.nan if diverged[seed, m] else C[seed, m, -1]),
                "final_H": float(np.nan if diverged[seed, m] else H[seed, m, -1]),
                "final_abs_excursion": float(np.nan if diverged[seed, m] else abs_excursion[seed, m, -1]),
                "auc_abs_excursion": float(np.nanmean(abs_excursion[seed, m])),
                "mean_abs_raw_drift": float(np.nanmean(raw_drift_abs[seed, m])),
                "mean_abs_observable_defect": float(np.nanmean(raw_obs_defect_abs[seed, m])),
                "final_full_loss": float(np.nan if diverged[seed, m] else full_loss_eval[seed, m, -1]),
                "auc_full_loss": float(np.nanmean(full_loss_eval[seed, m])),
                "final_abs_full_score": float(np.nan if diverged[seed, m] else abs(full_score_eval[seed, m, -1])),
                "auc_abs_full_score": float(np.nanmean(np.abs(full_score_eval[seed, m]))),
                "max_control_vector_norm": float(np.nanmax(control_vector_norm[seed, m])),
                "mean_control_vector_norm": float(np.nanmean(control_vector_norm[seed, m])),
                "mean_grad_norm": float(np.nanmean(grad_norm[seed, m])),
                "final_orbit_norm_sq": float(np.nan if diverged[seed, m] else orbit_norm_sq[seed, m, -1]),
            })

    seed_df = pd.DataFrame(seed_rows)
    baseline = seed_df[seed_df["family"] == METHOD_SGD].set_index("seed")

    summary_rows: List[Dict[str, float]] = []
    for spec in method_specs:
        method = spec["label"]
        family = spec["family"]
        alpha = float(spec["alpha"])
        sub = seed_df[seed_df["method"] == method].set_index("seed")
        joined = sub.join(baseline[[
            "final_abs_excursion",
            "auc_abs_excursion",
            "mean_abs_raw_drift",
            "mean_abs_observable_defect",
            "final_full_loss",
            "auc_full_loss",
            "final_abs_full_score",
            "auc_abs_full_score",
            "runtime_sec",
        ]], rsuffix="_sgd")
        summary_rows.append({
            "method": method,
            "family": family,
            "alpha": alpha,
            "divergence_rate": float(sub["diverged"].mean()),
            "mean_final_abs_excursion": float(sub["final_abs_excursion"].mean()),
            "mean_auc_abs_excursion": float(sub["auc_abs_excursion"].mean()),
            "mean_abs_raw_drift": float(sub["mean_abs_raw_drift"].mean()),
            "mean_abs_observable_defect": float(sub["mean_abs_observable_defect"].mean()),
            "mean_final_full_loss": float(sub["final_full_loss"].mean()),
            "mean_auc_full_loss": float(sub["auc_full_loss"].mean()),
            "mean_final_abs_full_score": float(sub["final_abs_full_score"].mean()),
            "mean_auc_abs_full_score": float(sub["auc_abs_full_score"].mean()),
            "mean_runtime_sec": float(sub["runtime_sec"].mean()),
            "mean_control_vector_norm": float(sub["mean_control_vector_norm"].mean()),
            "mean_grad_norm": float(sub["mean_grad_norm"].mean()),
            "paired_final_abs_excursion_ratio_vs_sgd": float((joined["final_abs_excursion"] / joined["final_abs_excursion_sgd"]).mean()),
            "paired_auc_abs_excursion_ratio_vs_sgd": float((joined["auc_abs_excursion"] / joined["auc_abs_excursion_sgd"]).mean()),
            "paired_mean_abs_raw_drift_ratio_vs_sgd": float((joined["mean_abs_raw_drift"] / joined["mean_abs_raw_drift_sgd"]).mean()),
            "paired_mean_abs_observable_defect_ratio_vs_sgd": float((joined["mean_abs_observable_defect"] / joined["mean_abs_observable_defect_sgd"]).mean()),
            "paired_final_abs_full_score_ratio_vs_sgd": float((joined["final_abs_full_score"] / joined["final_abs_full_score_sgd"]).mean()),
            "paired_auc_abs_full_score_ratio_vs_sgd": float((joined["auc_abs_full_score"] / joined["auc_abs_full_score_sgd"]).mean()),
            "paired_final_loss_gap_vs_sgd": float((joined["final_full_loss"] - joined["final_full_loss_sgd"]).mean()),
            "paired_auc_loss_gap_vs_sgd": float((joined["auc_full_loss"] - joined["auc_full_loss_sgd"]).mean()),
            "paired_runtime_overhead_frac_vs_sgd": float(((joined["runtime_sec"] - joined["runtime_sec_sgd"]) / joined["runtime_sec_sgd"]).mean()),
        })
    summary_df = pd.DataFrame(summary_rows)

    mean_abs_excursion = np.nanmean(abs_excursion, axis=0)
    band_abs_excursion = _stderr(abs_excursion)
    mean_abs_observable_defect = np.nanmean(raw_obs_defect_abs, axis=0)
    band_abs_observable_defect = _stderr(raw_obs_defect_abs)
    mean_full_loss = np.nanmean(full_loss_eval, axis=0)
    band_full_loss = _stderr(full_loss_eval)
    mean_control_vector = np.nanmean(control_vector_norm, axis=0)
    band_control_vector = _stderr(control_vector_norm)
    mean_abs_full_score = np.nanmean(np.abs(full_score_eval), axis=0)
    band_abs_full_score = _stderr(np.abs(full_score_eval))

    fig_dir = out_root / "data" / "defect_control"
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_dataframe(fig_dir / "seed_metrics.csv", seed_df)
    save_dataframe(fig_dir / "summary_metrics.csv", summary_df)

    traj_rows: List[Dict[str, float]] = []
    for m, spec in enumerate(method_specs):
        for k in range(steps + 1):
            traj_rows.append({
                "method": spec["label"],
                "family": spec["family"],
                "alpha": spec["alpha"],
                "step": int(k),
                "mean_abs_excursion": float(mean_abs_excursion[m, k]),
                "band_abs_excursion": float(band_abs_excursion[m, k]),
                "mean_control_vector_norm": float(np.nan if k == steps else mean_control_vector[m, k]),
                "band_control_vector_norm": float(np.nan if k == steps else band_control_vector[m, k]),
            })
        for j, es in enumerate(eval_steps):
            traj_rows.append({
                "method": spec["label"],
                "family": spec["family"],
                "alpha": spec["alpha"],
                "step": int(es),
                "mean_full_loss": float(mean_full_loss[m, j]),
                "band_full_loss": float(band_full_loss[m, j]),
                "mean_abs_full_score": float(mean_abs_full_score[m, j]),
                "band_abs_full_score": float(band_abs_full_score[m, j]),
            })
        for k in range(steps):
            traj_rows.append({
                "method": spec["label"],
                "family": spec["family"],
                "alpha": spec["alpha"],
                "step": int(k),
                "mean_abs_observable_defect": float(mean_abs_observable_defect[m, k]),
                "band_abs_observable_defect": float(band_abs_observable_defect[m, k]),
            })
    save_dataframe(fig_dir / "mean_trajectories.csv", pd.DataFrame(traj_rows))

    save_npz(
        fig_dir / "raw_arrays.npz",
        C=C,
        H=H,
        abs_excursion=abs_excursion,
        raw_drift_abs=raw_drift_abs,
        raw_obs_defect_abs=raw_obs_defect_abs,
        control_scalar=control_scalar,
        control_vector_norm=control_vector_norm,
        grad_norm=grad_norm,
        score_batch=score_batch,
        score_ema=score_ema,
        defect_c_rate=defect_c_rate,
        defect_c_rate_ema=defect_c_rate_ema,
        defect_h_rate=defect_h_rate,
        defect_h_rate_ema=defect_h_rate_ema,
        orbit_norm_sq=orbit_norm_sq,
        full_loss_eval=full_loss_eval,
        full_score_eval=full_score_eval,
        runtime_sec=runtime_sec,
        diverged=diverged,
        steps=np.arange(steps + 1),
        eval_steps=eval_steps,
    )
    save_json(
        fig_dir / "protocol_meta.json",
        {
            **cfg,
            "methods": methods,
            "selected_trajectory_labels": selected_labels,
            "protocol": {
                "paired_batches": True,
                "paired_initialization": True,
                "paired_dataset": True,
                "same_lr_batch_size_steps_across_methods": True,
                "controller_hyperparameters_swept": ["alpha"],
                "controller_hyperparameters_fixed": {
                    "beta": beta,
                    "eps": eps,
                    "sensitivity_floor": sensitivity_floor,
                    "adaptive_gain_cap": adaptive_gain_cap,
                    "control_clip": control_clip,
                },
                "evaluation_uses_full_dataset_loss_and_full_dataset_score": True,
                "primary_algorithm_metric": "symmetry excursion attenuation relative to the shared initial orbit coordinate",
                "secondary_observable_metric": "one-step drift magnitude of the ordinary orbit observable H = 0.5*(||a||^2+||b||^2)",
            },
        },
    )
    return {
        "methods": np.array(methods, dtype=object),
        "selected_labels": np.array(selected_labels, dtype=object),
        "alpha_values": np.array([spec["alpha"] for spec in method_specs], dtype=float),
        "families": np.array([spec["family"] for spec in method_specs], dtype=object),
        "steps": np.arange(steps + 1),
        "eval_steps": eval_steps,
        "mean_abs_excursion": mean_abs_excursion,
        "band_abs_excursion": band_abs_excursion,
        "mean_abs_observable_defect": mean_abs_observable_defect,
        "band_abs_observable_defect": band_abs_observable_defect,
        "mean_full_loss": mean_full_loss,
        "band_full_loss": band_full_loss,
        "mean_abs_full_score": mean_abs_full_score,
        "band_abs_full_score": band_abs_full_score,
        "mean_control_vector": mean_control_vector,
        "band_control_vector": band_control_vector,
        "summary_df": summary_df,
        "seed_df": seed_df,
    }
