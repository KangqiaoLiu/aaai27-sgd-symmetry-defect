from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .benchmarks import (
    apply_exact_rescaling,
    batch_indices,
    bracket_X_g,
    bracket_X_g_general,
    empirical_two_block_stats,
    fixed_dataset,
    initial_two_block,
    minibatch_two_block_gradients,
    noether_potential,
    nonlinear_generator,
    nonlinear_generator_hessian_quadratic,
    one_step_defect,
    one_step_defect_general,
    orbit_norm,
    sgd_map_jvp,
    single_target,
)
from .io_utils import save_dataframe, save_json, save_npz



def _iter_progress(iterable: Iterable, desc: str, enable: bool):
    if enable:
        return tqdm(iterable, desc=desc, leave=False)
    return iterable



def _sgd_update(a: np.ndarray, b: np.ndarray, ga_bar: np.ndarray, gb_bar: np.ndarray, lr: float) -> Tuple[np.ndarray, np.ndarray]:
    return a - lr * ga_bar, b - lr * gb_bar



def _stderr(x: np.ndarray) -> np.ndarray:
    if x.shape[0] <= 1:
        return np.zeros(x.shape[1:], dtype=float)
    return x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])



def _rolling_average_matrix(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x.copy()
    kernel = np.ones(window, dtype=float) / float(window)
    return np.stack([np.convolve(row, kernel, mode="valid") for row in x], axis=0)



def _rel_rmse(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.sqrt(np.mean(a**2))
    if denom <= 0.0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)) / denom)



def run_discrete_bridge(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    dim = cfg["dim"]
    steps = cfg["steps"]
    ensemble = cfg["ensemble"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    smooth_window = int(cfg.get("smooth_window", 25))
    target = single_target(dim, cfg["target_scale"])

    all_C = np.zeros((ensemble, steps + 1))
    all_drift = np.zeros((ensemble, steps))
    all_pred = np.zeros((ensemble, steps))
    all_noise = np.zeros((ensemble, steps))
    all_gradcorr = np.zeros((ensemble, steps))
    all_score = np.zeros((ensemble, steps))
    all_loss = np.zeros((ensemble, steps))

    for seed in _iter_progress(range(ensemble), desc="fig1 bridge", enable=show_progress):
        x, y = fixed_dataset(1000 + seed, cfg["train_size"], dim, target)
        batches = batch_indices(2000 + seed, steps, cfg["train_size"], batch_size)
        a, b = initial_two_block(3000 + seed, dim, cfg["init_scale"])
        all_C[seed, 0] = noether_potential(a, b)
        for k in range(steps):
            stats = empirical_two_block_stats(a, b, x, y, lr, batch_size)
            all_pred[seed, k] = stats["predicted_drift"]
            all_noise[seed, k] = stats["noise_term"]
            all_gradcorr[seed, k] = stats["grad_sq_correction"]
            all_score[seed, k] = stats["score"]
            all_loss[seed, k] = stats["loss"]

            idx = batches[k]
            xb, yb = x[idx], y[idx]
            _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
            a_next, b_next = _sgd_update(a, b, ga_bar, gb_bar, lr)
            c_next = noether_potential(a_next, b_next)
            all_drift[seed, k] = (c_next - all_C[seed, k]) / lr
            all_C[seed, k + 1] = c_next
            a, b = a_next, b_next

    all_cum_drift = np.cumsum(all_drift, axis=1)
    all_cum_pred = np.cumsum(all_pred, axis=1)
    all_cum_noise = np.cumsum(all_noise, axis=1)
    all_cum_gradcorr = np.cumsum(all_gradcorr, axis=1)

    all_roll_drift = _rolling_average_matrix(all_drift, smooth_window)
    all_roll_pred = _rolling_average_matrix(all_pred, smooth_window)
    all_roll_noise = _rolling_average_matrix(all_noise, smooth_window)

    mean = lambda x: x.mean(axis=0)

    mean_drift = mean(all_drift)
    mean_pred = mean(all_pred)
    mean_noise = mean(all_noise)
    mean_gradcorr = mean(all_gradcorr)

    mean_cum_drift = mean(all_cum_drift)
    mean_cum_pred = mean(all_cum_pred)
    mean_cum_noise = mean(all_cum_noise)
    mean_cum_gradcorr = mean(all_cum_gradcorr)

    mean_roll_drift = mean(all_roll_drift)
    mean_roll_pred = mean(all_roll_pred)
    mean_roll_noise = mean(all_roll_noise)

    residual = mean_drift - mean_pred
    diffusion_residual = mean_drift - mean_noise
    cum_residual = mean_cum_drift - mean_cum_pred
    cum_diffusion_residual = mean_cum_drift - mean_cum_noise
    # Paired per-seed residuals: the observed and predicted cumulative drifts
    # share trajectories, so the pathwise tracking claim lives at the level of
    # per-seed absolute residuals.  The diffusion-only deviation is signed
    # differently across seeds, so its ensemble mean is small even though it
    # fails per trajectory; medians and interquartile ranges of the absolute
    # residual expose this.
    abs_resid_full = np.abs(all_cum_drift - all_cum_pred)
    abs_resid_diff = np.abs(all_cum_drift - all_cum_noise)
    med_abs_resid_full = np.median(abs_resid_full, axis=0)
    med_abs_resid_diff = np.median(abs_resid_diff, axis=0)
    q25_abs_resid_full = np.percentile(abs_resid_full, 25, axis=0)
    q75_abs_resid_full = np.percentile(abs_resid_full, 75, axis=0)
    q25_abs_resid_diff = np.percentile(abs_resid_diff, 25, axis=0)
    q75_abs_resid_diff = np.percentile(abs_resid_diff, 75, axis=0)

    data = {
        "steps": np.arange(steps),
        "roll_steps": np.arange(smooth_window - 1, steps),
        "smooth_window": smooth_window,
        "mean_C": mean(all_C),
        "mean_drift": mean_drift,
        "mean_pred": mean_pred,
        "mean_noise": mean_noise,
        "mean_gradcorr": mean_gradcorr,
        "mean_score": mean(all_score),
        "mean_loss": mean(all_loss),
        "residual": residual,
        "diffusion_residual": diffusion_residual,
        "mean_cum_drift": mean_cum_drift,
        "mean_cum_pred": mean_cum_pred,
        "mean_cum_noise": mean_cum_noise,
        "mean_cum_gradcorr": mean_cum_gradcorr,
        "cum_residual": cum_residual,
        "cum_diffusion_residual": cum_diffusion_residual,
        "med_abs_resid_full": med_abs_resid_full,
        "med_abs_resid_diff": med_abs_resid_diff,
        "q25_abs_resid_full": q25_abs_resid_full,
        "q75_abs_resid_full": q75_abs_resid_full,
        "q25_abs_resid_diff": q25_abs_resid_diff,
        "q75_abs_resid_diff": q75_abs_resid_diff,
        "mean_roll_drift": mean_roll_drift,
        "mean_roll_pred": mean_roll_pred,
        "mean_roll_noise": mean_roll_noise,
        "drift_band": _stderr(all_drift),
        "pred_band": _stderr(all_pred),
        "noise_band": _stderr(all_noise),
        "gradcorr_band": _stderr(all_gradcorr),
        "cum_drift_band": _stderr(all_cum_drift),
        "cum_pred_band": _stderr(all_cum_pred),
        "cum_noise_band": _stderr(all_cum_noise),
        "roll_drift_band": _stderr(all_roll_drift),
        "roll_pred_band": _stderr(all_roll_pred),
        "roll_noise_band": _stderr(all_roll_noise),
    }

    summary = {
        "raw_rel_rmse_total": _rel_rmse(mean_drift, mean_pred),
        "raw_rel_rmse_diffusion": _rel_rmse(mean_drift, mean_noise),
        "cumulative_rel_rmse_total": _rel_rmse(mean_cum_drift, mean_cum_pred),
        "cumulative_rel_rmse_diffusion": _rel_rmse(mean_cum_drift, mean_cum_noise),
        "rolling_rel_rmse_total": _rel_rmse(mean_roll_drift, mean_roll_pred),
        "rolling_rel_rmse_diffusion": _rel_rmse(mean_roll_drift, mean_roll_noise),
        "raw_corr_total": float(np.corrcoef(mean_drift, mean_pred)[0, 1]),
        "raw_corr_diffusion": float(np.corrcoef(mean_drift, mean_noise)[0, 1]),
        "cumulative_corr_total": float(np.corrcoef(mean_cum_drift, mean_cum_pred)[0, 1]),
        "cumulative_corr_diffusion": float(np.corrcoef(mean_cum_drift, mean_cum_noise)[0, 1]),
        "rolling_corr_total": float(np.corrcoef(mean_roll_drift, mean_roll_pred)[0, 1]),
        "rolling_corr_diffusion": float(np.corrcoef(mean_roll_drift, mean_roll_noise)[0, 1]),
    }
    data["summary"] = summary

    fig_dir = out_root / "data" / "fig1_discrete_bridge"
    fig_dir.mkdir(parents=True, exist_ok=True)
    series = pd.DataFrame({
        "step": np.arange(steps),
        "observed_drift": mean_drift,
        "predicted_total": mean_pred,
        "noise_term": mean_noise,
        "grad_sq_correction": mean_gradcorr,
        "residual": residual,
        "diffusion_residual": diffusion_residual,
        "cumulative_observed_drift": mean_cum_drift,
        "cumulative_predicted_total": mean_cum_pred,
        "cumulative_noise_term": mean_cum_noise,
        "cumulative_grad_sq_correction": mean_cum_gradcorr,
        "cumulative_residual": cum_residual,
        "cumulative_diffusion_residual": cum_diffusion_residual,
        "median_abs_resid_full": med_abs_resid_full,
        "median_abs_resid_diff": med_abs_resid_diff,
        "score_full": data["mean_score"],
        "loss_full": data["mean_loss"],
        "drift_band": data["drift_band"],
        "pred_band": data["pred_band"],
        "noise_band": data["noise_band"],
        "gradcorr_band": data["gradcorr_band"],
        "cum_drift_band": data["cum_drift_band"],
        "cum_pred_band": data["cum_pred_band"],
        "cum_noise_band": data["cum_noise_band"],
    })
    save_dataframe(fig_dir / "series.csv", series)
    roll_df = pd.DataFrame({
        "step": data["roll_steps"],
        f"window_mean_observed_{smooth_window}": mean_roll_drift,
        f"window_mean_predicted_total_{smooth_window}": mean_roll_pred,
        f"window_mean_noise_term_{smooth_window}": mean_roll_noise,
        "roll_drift_band": data["roll_drift_band"],
        "roll_pred_band": data["roll_pred_band"],
        "roll_noise_band": data["roll_noise_band"],
    })
    save_dataframe(fig_dir / "rolling.csv", roll_df)
    save_npz(
        fig_dir / "arrays.npz",
        all_C=all_C,
        all_drift=all_drift,
        all_pred=all_pred,
        all_noise=all_noise,
        all_gradcorr=all_gradcorr,
        all_score=all_score,
        all_loss=all_loss,
        all_cum_drift=all_cum_drift,
        all_cum_pred=all_cum_pred,
        all_cum_noise=all_cum_noise,
        all_roll_drift=all_roll_drift,
        all_roll_pred=all_roll_pred,
        all_roll_noise=all_roll_noise,
    )
    save_json(fig_dir / "meta.json", {**cfg, **summary})
    return data



def run_mixed_response(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    dim = cfg["dim"]
    steps = cfg["steps"]
    ensemble = cfg["ensemble"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    pulse_h = cfg["pulse_h"]
    pulse_h_values = [float(h) for h in cfg.get("pulse_h_values", (pulse_h,))]
    response_window = cfg["response_window"]
    pulse_steps = list(cfg["pulse_steps"])
    probe_lags = list(cfg["probe_lags"])
    target = single_target(dim, cfg["target_scale"])

    lag_axis = np.arange(response_window + 1)
    all_curves = np.zeros((ensemble, len(pulse_steps), response_window + 1))
    all_contact = np.zeros((ensemble, len(pulse_steps)))
    # Same-time (lag-0) response is measured before any SGD step, so it is a
    # deterministic function of the checkpoint state; its finite-difference error
    # is the central-difference truncation (2/3) h^2 ||X||^2 + O(h^4).  The h sweep
    # calibrates exactly that.
    all_h_resp = np.zeros((ensemble, len(pulse_steps), len(pulse_h_values)))

    for seed in _iter_progress(range(ensemble), desc="fig2 response", enable=show_progress):
        x, y = fixed_dataset(7000 + seed, cfg["train_size"], dim, target)
        batches = batch_indices(8000 + seed, steps, cfg["train_size"], batch_size)
        a, b = initial_two_block(9000 + seed, dim, cfg["init_scale"])

        checkpoint_states: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for k in range(steps):
            if k in pulse_steps:
                checkpoint_states[k] = (a.copy(), b.copy())
            idx = batches[k]
            xb, yb = x[idx], y[idx]
            _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
            a, b = _sgd_update(a, b, ga_bar, gb_bar, lr)

        for j, k0 in enumerate(pulse_steps):
            a0, b0 = checkpoint_states[k0]
            contact = orbit_norm(a0, b0)
            all_contact[seed, j] = contact

            for hi, h in enumerate(pulse_h_values):
                ah_p, bh_p = apply_exact_rescaling(a0, b0, +h)
                ah_m, bh_m = apply_exact_rescaling(a0, b0, -h)
                all_h_resp[seed, j, hi] = (noether_potential(ah_p, bh_p) - noether_potential(ah_m, bh_m)) / (2.0 * h)

            def branch(sign: float) -> np.ndarray:
                a1, b1 = apply_exact_rescaling(a0, b0, sign * pulse_h)
                curve = np.zeros(response_window + 1)
                curve[0] = noether_potential(a1, b1)
                a_run = a1.copy()
                b_run = b1.copy()
                for lag in range(1, response_window + 1):
                    kk = k0 + lag - 1
                    idx = batches[kk]
                    xb, yb = x[idx], y[idx]
                    _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a_run, b_run, xb, yb)
                    a_run, b_run = _sgd_update(a_run, b_run, ga_bar, gb_bar, lr)
                    curve[lag] = noether_potential(a_run, b_run)
                return curve

            plus = branch(+1.0)
            minus = branch(-1.0)
            all_curves[seed, j] = (plus - minus) / (2.0 * pulse_h)

    mean_curves = all_curves.mean(axis=0)
    mean_contact = all_contact.mean(axis=0)
    same_time_response = mean_curves[:, 0]
    same_time_error = same_time_response - mean_contact

    mean_h_resp = all_h_resp.mean(axis=0)                      # (pulse, h)
    h_arr = np.array(pulse_h_values, dtype=float)
    h_error = mean_h_resp - mean_contact[:, None]
    h_truncation_prediction = (2.0 / 3.0) * (h_arr[None, :] ** 2) * mean_contact[:, None]
    h_error_ratio = h_error / h_truncation_prediction

    probe_values = {}
    for lag in probe_lags:
        probe_values[lag] = mean_curves[:, lag]

    data = {
        "lags": lag_axis,
        "pulse_steps": np.array(pulse_steps),
        "lag_curves": mean_curves,
        "same_time_response": same_time_response,
        "contact_prediction": mean_contact,
        "same_time_error": same_time_error,
        "probe_lags": np.array(probe_lags),
        "probe_values": probe_values,
        "pulse_h_values": h_arr,
        "h_same_time_response": mean_h_resp,
        "h_error": h_error,
        "h_truncation_prediction": h_truncation_prediction,
        "h_error_ratio": h_error_ratio,
    }

    fig_dir = out_root / "data" / "fig2_mixed_response"
    fig_dir.mkdir(parents=True, exist_ok=True)
    lag_rows: List[Dict[str, float]] = []
    for i, k0 in enumerate(pulse_steps):
        for lag, val in zip(lag_axis, mean_curves[i]):
            lag_rows.append({"pulse_step": k0, "lag": int(lag), "response_mean": float(val)})
    save_dataframe(fig_dir / "lags.csv", pd.DataFrame(lag_rows))

    eq_df = pd.DataFrame({
        "pulse_step": pulse_steps,
        "same_time_response": same_time_response,
        "contact_prediction": mean_contact,
        "same_time_error": same_time_error,
    })
    for lag in probe_lags:
        eq_df[f"response_lag_{lag}"] = probe_values[lag]
    save_dataframe(fig_dir / "summary.csv", eq_df)

    h_rows: List[Dict[str, float]] = []
    for i, k0 in enumerate(pulse_steps):
        for hi, h in enumerate(pulse_h_values):
            h_rows.append({
                "pulse_step": int(k0),
                "pulse_h": float(h),
                "same_time_response": float(mean_h_resp[i, hi]),
                "contact_prediction": float(mean_contact[i]),
                "same_time_error": float(h_error[i, hi]),
                "truncation_prediction": float(h_truncation_prediction[i, hi]),
                "error_over_truncation": float(h_error_ratio[i, hi]),
            })
    save_dataframe(fig_dir / "truncation_calibration.csv", pd.DataFrame(h_rows))

    save_npz(fig_dir / "arrays.npz", all_curves=all_curves, all_contact=all_contact, all_h_resp=all_h_resp)
    save_json(fig_dir / "meta.json", cfg)
    return data



def run_balance_selection(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    dim = cfg["dim"]
    steps = cfg["steps"]
    ensemble = cfg["ensemble"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    orbit_rhos = np.array(cfg["orbit_rhos"], dtype=float)
    target = single_target(dim, cfg["target_scale"])

    n_rho = len(orbit_rhos)
    all_C = np.zeros((ensemble, n_rho, steps + 1))
    all_score = np.zeros((ensemble, n_rho, steps))
    all_pred = np.zeros((ensemble, n_rho, steps))

    for seed in _iter_progress(range(ensemble), desc="fig3 balance", enable=show_progress):
        x, y = fixed_dataset(11000 + seed, cfg["train_size"], dim, target)
        batches = batch_indices(12000 + seed, steps, cfg["train_size"], batch_size)
        a_base, b_base = initial_two_block(13000 + seed, dim, cfg["init_scale"])

        for j, rho in enumerate(orbit_rhos):
            a, b = apply_exact_rescaling(a_base, b_base, rho)
            all_C[seed, j, 0] = noether_potential(a, b)
            for k in range(steps):
                stats = empirical_two_block_stats(a, b, x, y, lr, batch_size)
                all_score[seed, j, k] = stats["score"]
                all_pred[seed, j, k] = stats["predicted_drift"]
                idx = batches[k]
                xb, yb = x[idx], y[idx]
                _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
                a, b = _sgd_update(a, b, ga_bar, gb_bar, lr)
                all_C[seed, j, k + 1] = noether_potential(a, b)

    mean_C = all_C.mean(axis=0)
    mean_score = all_score.mean(axis=0)
    mean_pred = all_pred.mean(axis=0)

    c0 = all_C[:, :, [0]]
    sign0 = np.sign(c0)
    sign0[sign0 == 0.0] = 1.0
    scale0 = np.maximum(np.abs(c0), 1.0e-12)
    all_norm_C = all_C / c0
    all_abs_ratio = np.abs(all_C) / scale0
    all_restoring_score = -sign0 * all_score
    all_restoring_pred = -sign0 * all_pred

    mean_norm_C = all_norm_C.mean(axis=0)
    band_norm_C = _stderr(all_norm_C)
    mean_abs_ratio = all_abs_ratio.mean(axis=0)
    band_abs_ratio = _stderr(all_abs_ratio)
    mean_abs_C = np.abs(mean_C)
    band_C = _stderr(all_C)

    # Per-seed final contraction 1 - |C_T / C_0| and its across-seed t statistic:
    # the effect is small, so the honest claim is "small but resolved against
    # seed-to-seed variability".
    final_ratio_seed = all_abs_ratio[:, :, -1]
    contraction_seed = 1.0 - final_ratio_seed
    contraction_mean = contraction_seed.mean(axis=0)
    contraction_sd = contraction_seed.std(axis=0, ddof=1)
    contraction_sem = contraction_sd / np.sqrt(ensemble)
    with np.errstate(divide="ignore", invalid="ignore"):
        contraction_t = np.where(contraction_sem > 0, contraction_mean / contraction_sem, np.nan)

    data = {
        "steps": np.arange(steps + 1),
        "steps_pre": np.arange(steps),
        "orbit_rhos": orbit_rhos,
        "mean_C": mean_C,
        "mean_abs_C": mean_abs_C,
        "band_C": band_C,
        "mean_score": mean_score,
        "mean_pred": mean_pred,
        "mean_norm_C": mean_norm_C,
        "band_norm_C": band_norm_C,
        "mean_abs_ratio": mean_abs_ratio,
        "band_abs_ratio": band_abs_ratio,
        "mean_restoring_score": all_restoring_score.mean(axis=0),
        "band_restoring_score": _stderr(all_restoring_score),
        "mean_restoring_pred": all_restoring_pred.mean(axis=0),
        "band_restoring_pred": _stderr(all_restoring_pred),
        "contraction_mean": contraction_mean,
        "contraction_sem": contraction_sem,
        "contraction_t": contraction_t,
    }

    score_pred_corr = float(np.corrcoef(
        all_restoring_score.mean(axis=0).ravel(),
        all_restoring_pred.mean(axis=0).ravel(),
    )[0, 1])
    data["score_pred_corr"] = score_pred_corr

    fig_dir = out_root / "data" / "fig3_balance_selection"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, float]] = []
    for j, rho in enumerate(orbit_rhos):
        for k in range(steps):
            rows.append({
                "rho": float(rho),
                "step": int(k),
                "C": float(mean_C[j, k]),
                "normalized_C": float(data["mean_norm_C"][j, k]),
                "abs_mean_C": float(data["mean_abs_C"][j, k]),
                "abs_mean_normalized_C": float(np.abs(data["mean_norm_C"][j, k])),
                "mean_abs_ratio_per_run": float(data["mean_abs_ratio"][j, k]),
                "score": float(mean_score[j, k]),
                "predicted_drift": float(mean_pred[j, k]),
                "restoring_score": float(data["mean_restoring_score"][j, k]),
                "restoring_predicted_drift": float(data["mean_restoring_pred"][j, k]),
            })
        rows.append({
            "rho": float(rho),
            "step": int(steps),
            "C": float(mean_C[j, steps]),
            "normalized_C": float(data["mean_norm_C"][j, steps]),
            "abs_mean_C": float(data["mean_abs_C"][j, steps]),
            "abs_mean_normalized_C": float(np.abs(data["mean_norm_C"][j, steps])),
            "mean_abs_ratio_per_run": float(data["mean_abs_ratio"][j, steps]),
            "score": np.nan,
            "predicted_drift": np.nan,
            "restoring_score": np.nan,
            "restoring_predicted_drift": np.nan,
        })
    save_dataframe(fig_dir / "series.csv", pd.DataFrame(rows))

    stats_rows: List[Dict[str, float]] = []
    for j, rho in enumerate(orbit_rhos):
        stats_rows.append({
            "rho": float(rho),
            "final_abs_ratio_mean": float(final_ratio_seed[:, j].mean()),
            "contraction_mean": float(contraction_mean[j]),
            "contraction_sd": float(contraction_sd[j]),
            "contraction_sem": float(contraction_sem[j]),
            "contraction_t": float(contraction_t[j]),
            "ensemble": int(ensemble),
        })
    save_dataframe(fig_dir / "contraction_stats.csv", pd.DataFrame(stats_rows))

    save_npz(
        fig_dir / "arrays.npz",
        all_C=all_C,
        all_score=all_score,
        all_pred=all_pred,
        all_norm_C=all_norm_C,
        all_abs_ratio=all_abs_ratio,
        all_restoring_score=all_restoring_score,
        all_restoring_pred=all_restoring_pred,
        contraction_seed=contraction_seed,
    )
    save_json(fig_dir / "meta.json", {**cfg, "score_pred_corr": score_pred_corr})
    return data


def run_response_closure(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    """Multi-step response closure test of the ordinary-observable hierarchy.

    Identity under test, for every lag m >= 0 from a kick step k0:

        (L_X T_eta^m C)(theta_{k0})
            = (T_eta^m ||X||^2)(theta_{k0})
              + sum_{r=0}^{m-1} (T_eta^r Delta_X^eta T_eta^{m-1-r} C)(theta_{k0}).

    LHS: Richardson-extrapolated central difference of the propagated Noether
    potential after an exact orbit kick at the checkpoint, averaged over fresh
    probe batch streams (stream A).  RHS: for independent probe trajectories
    (stream B, disjoint from A), the single-sample adjoint estimator
    ||X(theta_m)||^2 - sum_r D(theta_r, B_r) . w_{r+1}, with
    w_{r+1} = DF_{B_{r+1}}^T ... DF_{B_{m-1}}^T X(theta_m) evaluated through the
    analytic Jacobian-vector product (the batch Hessian is symmetric, so the
    transpose action equals the forward action).  Agreement is therefore a
    statistical event between structurally different estimators with disjoint
    randomness.  The conserved-case reference (T_eta^m ||X||^2 alone, i.e. the
    hierarchy with the defect insertions deleted) is recorded per probe so that
    the test can also quantify by how much the unbroken-symmetry prediction
    fails.
    """
    dim = cfg["dim"]
    steps = cfg["steps"]
    ensemble = cfg["ensemble"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    kick_steps = [int(k) for k in cfg["kick_steps"]]
    max_lag = int(cfg["max_lag"])
    probes_lhs = int(cfg["probes_lhs"])
    probes_rhs = int(cfg["probes_rhs"])
    h = float(cfg["finite_diff_h"])
    target = single_target(dim, cfg["target_scale"])

    n_kick = len(kick_steps)
    n_lag = max_lag + 1
    lhs_seed = np.zeros((ensemble, n_kick, n_lag))
    lhs_sem_seed = np.zeros((ensemble, n_kick, n_lag))
    rhs_seed = np.zeros((ensemble, n_kick, n_lag))
    rhs_sem_seed = np.zeros((ensemble, n_kick, n_lag))
    noe_seed = np.zeros((ensemble, n_kick, n_lag))
    dft_seed = np.zeros((ensemble, n_kick, n_lag))
    crn_max_rel = np.zeros((ensemble, n_kick))

    def _kicked_curve(a0, b0, rho, idx_matrix, x, y):
        aa, bb = apply_exact_rescaling(a0, b0, rho)
        out = np.zeros(n_lag)
        out[0] = noether_potential(aa, bb)
        for lag in range(1, n_lag):
            xb, yb = x[idx_matrix[lag - 1]], y[idx_matrix[lag - 1]]
            _, _, ga, gb = minibatch_two_block_gradients(aa, bb, xb, yb)
            aa, bb = _sgd_update(aa, bb, ga, gb, lr)
            out[lag] = noether_potential(aa, bb)
        return out

    def _lhs_probe(a0, b0, idx_matrix, x, y):
        d_h = (_kicked_curve(a0, b0, +h, idx_matrix, x, y)
               - _kicked_curve(a0, b0, -h, idx_matrix, x, y)) / (2.0 * h)
        d_h2 = (_kicked_curve(a0, b0, +0.5 * h, idx_matrix, x, y)
                - _kicked_curve(a0, b0, -0.5 * h, idx_matrix, x, y)) / h
        return (4.0 * d_h2 - d_h) / 3.0

    def _rhs_probe(a0, b0, idx_matrix, x, y):
        A = np.zeros((n_lag, dim))
        B = np.zeros((n_lag, dim))
        A[0], B[0] = a0, b0
        D_a = np.zeros((max_lag, dim))
        D_b = np.zeros((max_lag, dim))
        for r in range(max_lag):
            xb, yb = x[idx_matrix[r]], y[idx_matrix[r]]
            da, db, a1, b1 = one_step_defect(A[r], B[r], xb, yb, lr)
            D_a[r], D_b[r] = da, db
            A[r + 1], B[r + 1] = a1, b1
        noe = np.zeros(n_lag)
        dft = np.zeros(n_lag)
        for lag in range(n_lag):
            noe[lag] = orbit_norm(A[lag], B[lag])
            acc = 0.0
            wa, wb = A[lag].copy(), -B[lag].copy()
            for r in range(lag - 1, -1, -1):
                acc += -(D_a[r] @ wa + D_b[r] @ wb)
                if r > 0:
                    xb, yb = x[idx_matrix[r]], y[idx_matrix[r]]
                    wa, wb = sgd_map_jvp(A[r], B[r], xb, yb, lr, wa, wb)
            dft[lag] = acc
        return noe + dft, noe, dft

    for seed in _iter_progress(range(ensemble), desc="fig5 closure", enable=show_progress):
        x, y = fixed_dataset(61000 + seed, cfg["train_size"], dim, target)
        batches = batch_indices(62000 + seed, steps, cfg["train_size"], batch_size)
        a, b = initial_two_block(63000 + seed, dim, cfg["init_scale"])

        checkpoint_states: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for k in range(max(kick_steps)):
            if k in kick_steps:
                checkpoint_states[k] = (a.copy(), b.copy())
            xb, yb = x[batches[k]], y[batches[k]]
            _, _, ga, gb = minibatch_two_block_gradients(a, b, xb, yb)
            a, b = _sgd_update(a, b, ga, gb, lr)
        if max(kick_steps) in kick_steps:
            checkpoint_states[max(kick_steps)] = (a.copy(), b.copy())

        for j, k0 in enumerate(kick_steps):
            a0, b0 = checkpoint_states[k0]
            rng_lhs = np.random.default_rng(64000 + 1000 * seed + j)
            rng_rhs = np.random.default_rng(74000 + 1000 * seed + j)

            lhs_vals = np.zeros((probes_lhs, n_lag))
            for p in range(probes_lhs):
                idx_matrix = rng_lhs.integers(0, x.shape[0], size=(max_lag, batch_size))
                lhs_vals[p] = _lhs_probe(a0, b0, idx_matrix, x, y)
            lhs_seed[seed, j] = lhs_vals.mean(axis=0)
            lhs_sem_seed[seed, j] = lhs_vals.std(axis=0, ddof=1) / np.sqrt(probes_lhs)

            rhs_vals = np.zeros((probes_rhs, n_lag))
            noe_vals = np.zeros((probes_rhs, n_lag))
            dft_vals = np.zeros((probes_rhs, n_lag))
            for p in range(probes_rhs):
                idx_matrix = rng_rhs.integers(0, x.shape[0], size=(max_lag, batch_size))
                rhs_vals[p], noe_vals[p], dft_vals[p] = _rhs_probe(a0, b0, idx_matrix, x, y)
            rhs_seed[seed, j] = rhs_vals.mean(axis=0)
            rhs_sem_seed[seed, j] = rhs_vals.std(axis=0, ddof=1) / np.sqrt(probes_rhs)
            noe_seed[seed, j] = noe_vals.mean(axis=0)
            dft_seed[seed, j] = dft_vals.mean(axis=0)

            # Common-random-number per-realization check: with a shared batch
            # stream the identity telescopes pathwise, so LHS and RHS must agree
            # to finite-difference truncation, independent of any statistics.
            idx_crn = np.random.default_rng(84000 + 1000 * seed + j).integers(
                0, x.shape[0], size=(max_lag, batch_size))
            lhs_crn = _lhs_probe(a0, b0, idx_crn, x, y)
            rhs_crn, _, _ = _rhs_probe(a0, b0, idx_crn, x, y)
            denom = np.maximum(np.abs(lhs_crn), 1.0e-12)
            crn_max_rel[seed, j] = float(np.max(np.abs(lhs_crn - rhs_crn) / denom))

    resid_seed = lhs_seed - rhs_seed
    resid_mean = resid_seed.mean(axis=0)
    resid_sem = _stderr(resid_seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_closure = np.where(resid_sem > 0, resid_mean / resid_sem, np.nan)

    naive_gap_seed = lhs_seed - noe_seed
    naive_gap_mean = naive_gap_seed.mean(axis=0)
    naive_gap_sem = _stderr(naive_gap_seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_naive = np.where(naive_gap_sem > 0, naive_gap_mean / naive_gap_sem, np.nan)

    data = {
        "kick_steps": np.array(kick_steps, dtype=int),
        "lags": np.arange(n_lag),
        "lhs_mean": lhs_seed.mean(axis=0),
        "lhs_band": _stderr(lhs_seed),
        "rhs_mean": rhs_seed.mean(axis=0),
        "rhs_band": _stderr(rhs_seed),
        "noe_mean": noe_seed.mean(axis=0),
        "noe_band": _stderr(noe_seed),
        "dft_mean": dft_seed.mean(axis=0),
        "resid_mean": resid_mean,
        "resid_sem": resid_sem,
        "z_closure": z_closure,
        "z_naive": z_naive,
        "crn_max_rel": crn_max_rel,
    }

    fig_dir = out_root / "data" / "fig5_response_closure"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, float]] = []
    for j, k0 in enumerate(kick_steps):
        for lag in range(n_lag):
            rows.append({
                "kick_step": int(k0),
                "lag": int(lag),
                "measured_response": float(data["lhs_mean"][j, lag]),
                "measured_band": float(data["lhs_band"][j, lag]),
                "hierarchy_prediction": float(data["rhs_mean"][j, lag]),
                "hierarchy_band": float(data["rhs_band"][j, lag]),
                "conserved_reference": float(data["noe_mean"][j, lag]),
                "defect_accumulation": float(data["dft_mean"][j, lag]),
                "closure_residual": float(resid_mean[j, lag]),
                "closure_residual_sem": float(resid_sem[j, lag]),
                "z_closure": float(z_closure[j, lag]),
                "z_conserved_gap": float(z_naive[j, lag]),
            })
    save_dataframe(fig_dir / "series.csv", pd.DataFrame(rows))
    save_npz(
        fig_dir / "arrays.npz",
        lhs_seed=lhs_seed,
        rhs_seed=rhs_seed,
        noe_seed=noe_seed,
        dft_seed=dft_seed,
        lhs_sem_seed=lhs_sem_seed,
        rhs_sem_seed=rhs_sem_seed,
        crn_max_rel=crn_max_rel,
    )
    summary = {
        "max_abs_z_closure": float(np.nanmax(np.abs(z_closure))),
        "max_abs_z_closure_positive_lag": float(np.nanmax(np.abs(z_closure[:, 1:]))),
        "min_abs_z_conserved_final_lag": float(np.nanmin(np.abs(z_naive[:, -1]))),
        "max_abs_z_conserved_final_lag": float(np.nanmax(np.abs(z_naive[:, -1]))),
        "conserved_rel_gap_final_lag_min": float(np.min(np.abs(naive_gap_mean[:, -1]) / np.abs(lhs_seed.mean(axis=0)[:, -1]))),
        "conserved_rel_gap_final_lag_max": float(np.max(np.abs(naive_gap_mean[:, -1]) / np.abs(lhs_seed.mean(axis=0)[:, -1]))),
        "crn_max_rel_residual": float(crn_max_rel.max()),
    }
    data["summary"] = summary
    save_json(fig_dir / "meta.json", {**cfg, **summary})
    return data



def run_defect_remainder(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    """Direct test of the defect small-step expansion and its Taylor remainder.

    For the linear rescaling generator (beta = 0) the defect equals
    eta [X, g_B] exactly, so the measured remainder must sit at the numerical
    floor.  For the nonlinear per-sample generators X_beta with beta != 0 the
    remainder is genuine; the test checks the eta^2 scaling and the pathwise
    Taylor bound ||R|| <= eta^2/2 sup_s ||(grad^2 X)(theta - s eta g)[g, g]||
    with the directional Hessian evaluated in closed form.
    """
    dim = cfg["dim"]
    steps = cfg["steps"]
    ensemble = cfg["ensemble"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    checkpoint = int(cfg["checkpoint"])
    betas = [float(v) for v in cfg["betas"]]
    eta_values = lr * np.array([float(f) for f in cfg["eta_factors"]])
    n_probe = int(cfg["probe_batches"])
    s_grid = np.linspace(0.0, 1.0, int(cfg["bound_s_grid"]))
    target = single_target(dim, cfg["target_scale"])

    n_eta = len(eta_values)
    n_beta = len(betas)
    remainder_seed = np.zeros((ensemble, n_beta, n_eta))
    bound_seed = np.zeros((ensemble, n_beta, n_eta))

    for seed in _iter_progress(range(ensemble), desc="fig6 remainder", enable=show_progress):
        x, y = fixed_dataset(15000 + seed, cfg["train_size"], dim, target)
        batches = batch_indices(16000 + seed, steps, cfg["train_size"], batch_size)
        a, b = initial_two_block(17000 + seed, dim, cfg["init_scale"])
        for k in range(checkpoint):
            xb, yb = x[batches[k]], y[batches[k]]
            _, _, ga, gb = minibatch_two_block_gradients(a, b, xb, yb)
            a, b = _sgd_update(a, b, ga, gb, lr)

        rng = np.random.default_rng(48000 + seed)
        idx = rng.integers(0, x.shape[0], size=(n_probe, batch_size))
        for bi, beta in enumerate(betas):
            for e, eta in enumerate(eta_values):
                rem_vals = np.zeros(n_probe)
                bnd_vals = np.zeros(n_probe)
                for i in range(n_probe):
                    xb, yb = x[idx[i]], y[idx[i]]
                    d_a, d_b, _, _ = one_step_defect_general(a, b, xb, yb, float(eta), beta)
                    br_a, br_b = bracket_X_g_general(a, b, xb, yb, beta)
                    r_a = d_a - float(eta) * br_a
                    r_b = d_b - float(eta) * br_b
                    rem_vals[i] = np.sqrt(r_a @ r_a + r_b @ r_b)
                    _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
                    sup_h = 0.0
                    for s in s_grid:
                        h_a, h_b = nonlinear_generator_hessian_quadratic(
                            a - s * float(eta) * ga_bar, b - s * float(eta) * gb_bar,
                            beta, ga_bar, gb_bar)
                        sup_h = max(sup_h, float(np.sqrt(h_a @ h_a + h_b @ h_b)))
                    bnd_vals[i] = 0.5 * float(eta) ** 2 * sup_h
                remainder_seed[seed, bi, e] = rem_vals.mean()
                bound_seed[seed, bi, e] = bnd_vals.mean()

    remainder_mean = remainder_seed.mean(axis=0)
    bound_mean = bound_seed.mean(axis=0)
    slopes = {}
    for bi, beta in enumerate(betas):
        if remainder_mean[bi].min() > 0.0:
            slopes[beta] = float(np.polyfit(np.log(eta_values), np.log(remainder_mean[bi]), 1)[0])
        else:
            slopes[beta] = float("nan")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(bound_mean > 0, remainder_mean / bound_mean, np.nan)

    data = {
        "betas": np.array(betas),
        "eta_values": eta_values,
        "remainder_mean": remainder_mean,
        "bound_mean": bound_mean,
        "bound_ratio": ratio,
        "slopes": slopes,
    }

    fig_dir = out_root / "data" / "fig6_defect_remainder"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, float]] = []
    for bi, beta in enumerate(betas):
        for e, eta in enumerate(eta_values):
            rows.append({
                "beta": float(beta),
                "eta": float(eta),
                "mean_remainder_norm": float(remainder_mean[bi, e]),
                "mean_taylor_bound": float(bound_mean[bi, e]),
                "remainder_over_bound": float(ratio[bi, e]),
            })
    save_dataframe(fig_dir / "remainder_scaling.csv", pd.DataFrame(rows))
    save_npz(fig_dir / "arrays.npz", remainder_seed=remainder_seed, bound_seed=bound_seed,
             eta_values=eta_values, betas=np.array(betas))
    summary = {
        "slopes": {str(k): v for k, v in slopes.items()},
        "linear_floor_max": float(remainder_mean[betas.index(0.0)].max()) if 0.0 in betas else float("nan"),
        "max_bound_ratio_nonlinear": float(np.nanmax(ratio[[bi for bi, bv in enumerate(betas) if bv != 0.0]])) if any(bv != 0.0 for bv in betas) else float("nan"),
    }
    data["summary"] = summary
    save_json(fig_dir / "meta.json", {**cfg, **summary})
    return data



def _one_step_state(a: np.ndarray, b: np.ndarray, xb: np.ndarray, yb: np.ndarray, lr: float) -> Tuple[np.ndarray, np.ndarray]:
    _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
    return _sgd_update(a, b, ga_bar, gb_bar, lr)


def _estimate_defect_sides(
    a: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    lr: float,
    h: float,
    probe_batches_lhs: int,
    probe_batches_rhs: int,
    rng_lhs: np.random.Generator,
    rng_rhs: np.random.Generator,
) -> Dict[str, float]:
    """Estimate both sides of L_X T_eta H = T_eta (L_X H) + Delta_X^eta H.

    The two sides use disjoint randomness and structurally different estimators:
    the left side differentiates the propagated observable along the exact orbit
    (finite differences, batch stream rng_lhs), while the right side reconstructs
    the same quantity from the explicit one-step defect formula evaluated with the
    analytic Jacobian-vector product DF_B X (batch stream rng_rhs).  Agreement is
    therefore a statistical event, not an algebraic identity of the estimator.

    Observables: H = C (Noether potential, grad C = X) and H = 0.5||theta||^2
    (ordinary orbit observable, L_X H = 2C).
    """
    # Richardson-extrapolated central differences: combining step sizes h and h/2
    # as (4 D_{h/2} - D_h)/3 removes the O(h^2) truncation bias, so the residual
    # of the two-sided comparison is a genuinely centered statistic (bias O(h^4),
    # far below the Monte Carlo standard error).
    states = {}
    for hh in (h, 0.5 * h):
        states[hh] = (
            apply_exact_rescaling(a, b, +hh),
            apply_exact_rescaling(a, b, -hh),
        )

    lhs_C = np.zeros(probe_batches_lhs, dtype=float)
    lhs_H = np.zeros(probe_batches_lhs, dtype=float)
    idx_lhs = rng_lhs.integers(0, x.shape[0], size=(probe_batches_lhs, batch_size))
    for i in range(probe_batches_lhs):
        xb, yb = x[idx_lhs[i]], y[idx_lhs[i]]
        fd_C = {}
        fd_H = {}
        for hh, ((ap, bp), (am, bm)) in states.items():
            ap1, bp1 = _one_step_state(ap, bp, xb, yb, lr)
            am1, bm1 = _one_step_state(am, bm, xb, yb, lr)
            fd_C[hh] = (noether_potential(ap1, bp1) - noether_potential(am1, bm1)) / (2.0 * hh)
            fd_H[hh] = 0.5 * (orbit_norm(ap1, bp1) - orbit_norm(am1, bm1)) / (2.0 * hh)
        lhs_C[i] = (4.0 * fd_C[0.5 * h] - fd_C[h]) / 3.0
        lhs_H[i] = (4.0 * fd_H[0.5 * h] - fd_H[h]) / 3.0

    rhs_C = np.zeros(probe_batches_rhs, dtype=float)
    rhs_H = np.zeros(probe_batches_rhs, dtype=float)
    defect_C = np.zeros(probe_batches_rhs, dtype=float)
    defect_H = np.zeros(probe_batches_rhs, dtype=float)
    idx_rhs = rng_rhs.integers(0, x.shape[0], size=(probe_batches_rhs, batch_size))
    for i in range(probe_batches_rhs):
        xb, yb = x[idx_rhs[i]], y[idx_rhs[i]]
        d_a, d_b, a1, b1 = one_step_defect(a, b, xb, yb, lr)
        delta_C = -(d_a @ a1 + d_b @ (-b1))          # -D . grad C(F_B theta), grad C = X
        delta_H = -(d_a @ a1 + d_b @ b1)             # -D . grad H(F_B theta), grad H = theta
        rhs_C[i] = orbit_norm(a1, b1) + delta_C      # T_eta ||X||^2 + Delta_X^eta C
        rhs_H[i] = 2.0 * noether_potential(a1, b1) + delta_H
        defect_C[i] = delta_C
        defect_H[i] = delta_H

    def _sem(v: np.ndarray) -> float:
        return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0

    return {
        "lhs_C": float(lhs_C.mean()), "lhs_C_sem": _sem(lhs_C),
        "rhs_C": float(rhs_C.mean()), "rhs_C_sem": _sem(rhs_C),
        "lhs_H": float(lhs_H.mean()), "lhs_H_sem": _sem(lhs_H),
        "rhs_H": float(rhs_H.mean()), "rhs_H_sem": _sem(rhs_H),
        "defect_C": float(defect_C.mean()), "defect_C_sem": _sem(defect_C),
        "defect_H": float(defect_H.mean()), "defect_H_sem": _sem(defect_H),
    }


def _eta_scaling_probe(
    a: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    eta_values: np.ndarray,
    n_probe: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Falsifiable small-step test of Delta_X^eta C = -eta E_B[[X, g_B].X] + O(eta^2).

    For each eta the exact defect projection Delta(eta) = -E_B[D_eta . X(F_B theta)]
    is compared against BOTH signs of the leading bracket prediction.  The residual
    against the correct sign must scale as O(eta^2); against the wrong sign it is
    O(eta) with a large constant, so the diagnostic can reject a wrong defect
    formula -- it is a test that can fail.
    """
    idx = rng.integers(0, x.shape[0], size=(n_probe, batch_size))
    bracket_dot_X = np.zeros(n_probe, dtype=float)
    for i in range(n_probe):
        xb, yb = x[idx[i]], y[idx[i]]
        br_a, br_b = bracket_X_g(a, b, xb, yb)
        bracket_dot_X[i] = br_a @ a + br_b @ (-b)
    mean_bracket_dot_X = float(bracket_dot_X.mean())

    delta = np.zeros(len(eta_values), dtype=float)
    for e, eta in enumerate(eta_values):
        vals = np.zeros(n_probe, dtype=float)
        for i in range(n_probe):
            xb, yb = x[idx[i]], y[idx[i]]
            d_a, d_b, a1, b1 = one_step_defect(a, b, xb, yb, float(eta))
            vals[i] = -(d_a @ a1 + d_b @ (-b1))
        delta[e] = float(vals.mean())

    lead_correct = -eta_values * mean_bracket_dot_X
    lead_wrong = +eta_values * mean_bracket_dot_X
    return {
        "delta": delta,
        "lead_correct": lead_correct,
        "lead_wrong": lead_wrong,
        "resid_correct": np.abs(delta - lead_correct),
        "resid_wrong": np.abs(delta - lead_wrong),
        "mean_bracket_dot_X": np.array([mean_bracket_dot_X]),
    }


def run_observable_defect(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    dim = cfg["dim"]
    steps = cfg["steps"]
    ensemble = cfg["ensemble"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    checkpoint_steps = [int(k) for k in cfg["checkpoint_steps"]]
    h = float(cfg["finite_diff_h"])
    probe_batches_lhs = int(cfg["probe_batches_lhs"])
    probe_batches_rhs = int(cfg["probe_batches_rhs"])
    eta_factors = np.array([float(f) for f in cfg.get("eta_factors", (4.0, 2.0, 1.0, 0.5, 0.25, 0.125))])
    eta_values = lr * eta_factors
    eta_probe_batches = int(cfg.get("eta_probe_batches", 256))
    eta_checkpoint = int(cfg.get("eta_checkpoint", 60))
    target = single_target(dim, cfg["target_scale"])

    n_ckpt = len(checkpoint_steps)
    n_eta = len(eta_values)
    side_keys = ["lhs_C", "rhs_C", "lhs_H", "rhs_H", "defect_C", "defect_H"]
    seed_stats = {k: np.zeros((ensemble, n_ckpt), dtype=float) for k in side_keys}
    seed_sems = {k: np.zeros((ensemble, n_ckpt), dtype=float) for k in side_keys}
    eta_delta_seed = np.zeros((ensemble, n_eta), dtype=float)
    eta_resid_correct_seed = np.zeros((ensemble, n_eta), dtype=float)
    eta_resid_wrong_seed = np.zeros((ensemble, n_eta), dtype=float)

    for seed in _iter_progress(range(ensemble), desc="fig4 observable", enable=show_progress):
        x, y = fixed_dataset(15000 + seed, cfg["train_size"], dim, target)
        batches = batch_indices(16000 + seed, steps, cfg["train_size"], batch_size)
        a, b = initial_two_block(17000 + seed, dim, cfg["init_scale"])

        checkpoint_states: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        wanted = set(checkpoint_steps) | {eta_checkpoint}
        if 0 in wanted:
            checkpoint_states[0] = (a.copy(), b.copy())

        for k in range(steps):
            idx = batches[k]
            xb, yb = x[idx], y[idx]
            _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
            a, b = _sgd_update(a, b, ga_bar, gb_bar, lr)
            if (k + 1) in wanted:
                checkpoint_states[k + 1] = (a.copy(), b.copy())

        for j, ck in enumerate(checkpoint_steps):
            a0, b0 = checkpoint_states[ck]
            rng_lhs = np.random.default_rng(18000 + 1000 * seed + j)
            rng_rhs = np.random.default_rng(28000 + 1000 * seed + j)
            sides = _estimate_defect_sides(
                a0, b0, x, y, batch_size, lr, h, probe_batches_lhs, probe_batches_rhs, rng_lhs, rng_rhs
            )
            for k in side_keys:
                seed_stats[k][seed, j] = sides[k]
                seed_sems[k][seed, j] = sides[f"{k}_sem"]

        a0, b0 = checkpoint_states[eta_checkpoint]
        rng_eta = np.random.default_rng(38000 + seed)
        scal = _eta_scaling_probe(a0, b0, x, y, batch_size, eta_values, eta_probe_batches, rng_eta)
        eta_delta_seed[seed] = scal["delta"]
        eta_resid_correct_seed[seed] = scal["resid_correct"]
        eta_resid_wrong_seed[seed] = scal["resid_wrong"]

    means = {k: seed_stats[k].mean(axis=0) for k in side_keys}
    bands = {k: _stderr(seed_stats[k]) for k in side_keys}
    resid_C_seed = seed_stats["lhs_C"] - seed_stats["rhs_C"]
    resid_H_seed = seed_stats["lhs_H"] - seed_stats["rhs_H"]
    residual_C = resid_C_seed.mean(axis=0)
    residual_H = resid_H_seed.mean(axis=0)
    residual_C_sem = _stderr(resid_C_seed)
    residual_H_sem = _stderr(resid_H_seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_C = np.where(residual_C_sem > 0, residual_C / residual_C_sem, np.nan)
        z_H = np.where(residual_H_sem > 0, residual_H / residual_H_sem, np.nan)

    eta_resid_correct = eta_resid_correct_seed.mean(axis=0)
    eta_resid_wrong = eta_resid_wrong_seed.mean(axis=0)
    slope_correct = float(np.polyfit(np.log(eta_values), np.log(eta_resid_correct), 1)[0])
    slope_wrong = float(np.polyfit(np.log(eta_values), np.log(eta_resid_wrong), 1)[0])

    data = {
        "run_id": cfg["version"],
        "checkpoint_steps": np.array(checkpoint_steps, dtype=int),
        "lhs_C": means["lhs_C"], "rhs_C": means["rhs_C"],
        "lhs_C_band": bands["lhs_C"], "rhs_C_band": bands["rhs_C"],
        "lhs_H": means["lhs_H"], "rhs_H": means["rhs_H"],
        "lhs_H_band": bands["lhs_H"], "rhs_H_band": bands["rhs_H"],
        "defect_C": means["defect_C"], "defect_H": means["defect_H"],
        "residual_C": residual_C, "residual_C_sem": residual_C_sem, "z_C": z_C,
        "residual_H": residual_H, "residual_H_sem": residual_H_sem, "z_H": z_H,
        "eta_values": eta_values,
        "eta_resid_correct": eta_resid_correct,
        "eta_resid_wrong": eta_resid_wrong,
        "eta_slope_correct": slope_correct,
        "eta_slope_wrong": slope_wrong,
    }

    fig_dir = out_root / "data" / "fig4_observable_defect"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, float]] = []
    for j, ck in enumerate(checkpoint_steps):
        summary_rows.append({
            "checkpoint_step": int(ck),
            "lhs_C": float(means["lhs_C"][j]),
            "rhs_C": float(means["rhs_C"][j]),
            "lhs_C_band": float(bands["lhs_C"][j]),
            "rhs_C_band": float(bands["rhs_C"][j]),
            "residual_C": float(residual_C[j]),
            "residual_C_sem": float(residual_C_sem[j]),
            "z_C": float(z_C[j]),
            "lhs_H": float(means["lhs_H"][j]),
            "rhs_H": float(means["rhs_H"][j]),
            "residual_H": float(residual_H[j]),
            "residual_H_sem": float(residual_H_sem[j]),
            "z_H": float(z_H[j]),
            "mean_defect_C": float(means["defect_C"][j]),
            "mean_defect_H": float(means["defect_H"][j]),
        })
    save_dataframe(fig_dir / "summary.csv", pd.DataFrame(summary_rows))

    eta_rows: List[Dict[str, float]] = []
    for e, eta in enumerate(eta_values):
        eta_rows.append({
            "eta": float(eta),
            "mean_delta": float(eta_delta_seed[:, e].mean()),
            "resid_correct_sign": float(eta_resid_correct[e]),
            "resid_wrong_sign": float(eta_resid_wrong[e]),
        })
    eta_df = pd.DataFrame(eta_rows)
    save_dataframe(fig_dir / "eta_scaling.csv", eta_df)

    checkpoint_rows: List[Dict[str, float]] = []
    for seed in range(ensemble):
        for j, ck in enumerate(checkpoint_steps):
            checkpoint_rows.append({
                "seed": int(seed),
                "checkpoint_step": int(ck),
                "lhs_C_seed": float(seed_stats["lhs_C"][seed, j]),
                "rhs_C_seed": float(seed_stats["rhs_C"][seed, j]),
                "residual_C_seed": float(resid_C_seed[seed, j]),
                "lhs_H_seed": float(seed_stats["lhs_H"][seed, j]),
                "rhs_H_seed": float(seed_stats["rhs_H"][seed, j]),
                "residual_H_seed": float(resid_H_seed[seed, j]),
            })
    save_dataframe(fig_dir / "checkpoints.csv", pd.DataFrame(checkpoint_rows))
    save_npz(
        fig_dir / "arrays.npz",
        **{f"seed_{k}": seed_stats[k] for k in side_keys},
        eta_values=eta_values,
        eta_delta_seed=eta_delta_seed,
        eta_resid_correct_seed=eta_resid_correct_seed,
        eta_resid_wrong_seed=eta_resid_wrong_seed,
    )
    save_json(fig_dir / "meta.json", {
        **cfg,
        "eta_slope_correct": slope_correct,
        "eta_slope_wrong": slope_wrong,
        "estimator_note": (
            "LHS: central finite differences of the propagated observable along the exact "
            "rescaling orbit, batch stream rng_lhs. RHS: T_eta(L_X H) + Delta_X^eta H with the "
            "defect evaluated from the explicit formula using the analytic Jacobian-vector "
            "product DF_B X, batch stream rng_rhs (disjoint from rng_lhs)."
        ),
    })
    return data
