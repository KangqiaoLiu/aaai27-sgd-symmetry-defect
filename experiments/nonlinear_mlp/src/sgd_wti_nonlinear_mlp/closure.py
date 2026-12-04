"""Multi-step response closure of the ordinary-observable hierarchy on the
two-layer ReLU benchmark.

Identity under test, for every lag m >= 0 from a kick step k0:

    (L_X T_eta^m C)(theta_{k0})
        = (T_eta^m ||X||^2)(theta_{k0})
          + sum_{r=0}^{m-1} (T_eta^r Delta_X^eta T_eta^{m-1-r} C)(theta_{k0}).

The protocol mirrors the linear-benchmark closure lane verbatim.  LHS:
Richardson-extrapolated central difference of the propagated Noether potential
after an exact orbit kick (W, v) -> (e^{+-h} W, e^{-+h} v), averaged over fresh
probe batch streams (stream A).  The kick itself never changes activation
patterns, because pre-activations scale by the positive factor e^{rho}.  RHS:
for probe trajectories on a disjoint stream B, the single-sample adjoint
estimator ||X(theta_m)||^2 - sum_r D(theta_r, B_r) . w_{r+1}, with
w_{r+1} = DF_{B_{r+1}}^T ... DF_{B_{m-1}}^T X(theta_m) evaluated through the
analytic Jacobian-vector product of the SGD map under the active-set
convention; the fixed-pattern batch Hessian is symmetric, so the transpose
action equals the forward action.  The defect D = X(F_B theta) - DF_B X(theta)
is evaluated from its definition, so the common-random-number telescoping check
is definitional and validates the implementation per realization.
"""
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .benchmarks import (
    apply_exact_rescaling,
    batch_mean_grads,
    noether_potential,
    orbit_norm_sq,
    teacher_dataset,
    initial_params,
    batch_indices,
)
from .io_utils import save_dataframe, save_json, save_npz

# Seed family disjoint from the bridge/restoring/control lanes of this package
# (41000-43000 + offsets) and from every other package in the repository.
SEED_CL_DATA, SEED_CL_BATCH, SEED_CL_INIT = 44000, 45000, 46000
SEED_CL_LHS, SEED_CL_RHS, SEED_CL_CRN = 47000, 48000, 49000


def _stderr(x: np.ndarray) -> np.ndarray:
    if x.shape[0] <= 1:
        return np.zeros(x.shape[1:], dtype=float)
    return np.std(x, axis=0, ddof=1) / np.sqrt(x.shape[0])


def sgd_map_jvp(w: np.ndarray, v: np.ndarray, xb: np.ndarray, yb: np.ndarray,
                lr: float, u_w: np.ndarray, u_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Directional derivative of the SGD map F_B along (u_w, u_v) at (w, v),
    with the activation pattern held at its value at (w, v) (active-set
    convention).  Because the fixed-pattern batch Hessian is symmetric, this
    also implements the transpose action DF_B^T needed by the adjoint pass."""
    n = xb.shape[0]
    pre = xb @ w.T
    mask = pre > 0.0
    act = np.maximum(pre, 0.0)
    f = act @ v
    e = f - yb
    d_pre = xb @ u_w.T
    d_act = mask * d_pre
    d_f = d_act @ v + act @ u_v
    # d g_v = mean_z [ d_e * act + e * d_act ]
    d_g_v = (d_f[:, None] * act + e[:, None] * d_act).mean(axis=0)
    # d g_w = mean_z [ d_e * (v o mask) + e * (u_v o mask) ] x^T
    d_coef = d_f[:, None] * mask * v[None, :] + e[:, None] * mask * u_v[None, :]
    d_g_w = d_coef.T @ xb / n
    return u_w - lr * d_g_w, u_v - lr * d_g_v


def one_step_defect(w: np.ndarray, v: np.ndarray, xb: np.ndarray, yb: np.ndarray,
                    lr: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact one-step defect D = X(F_B(theta)) - DF_B(theta) X(theta) for the
    rescaling generator X(W, v) = (W, -v), plus the stepped state."""
    g_w, g_v = batch_mean_grads(w, v, xb, yb)
    w1, v1 = w - lr * g_w, v - lr * g_v
    j_w, j_v = sgd_map_jvp(w, v, xb, yb, lr, w, -v)
    return w1 - j_w, (-v1) - j_v, w1, v1


def run_response_closure(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    steps = cfg["steps"]
    ensemble = cfg["ensemble"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    kick_steps = [int(k) for k in cfg["kick_steps"]]
    max_lag = int(cfg["max_lag"])
    probes_lhs = int(cfg["probes_lhs"])
    probes_rhs = int(cfg["probes_rhs"])
    h = float(cfg["finite_diff_h"])

    n_kick = len(kick_steps)
    n_lag = max_lag + 1
    lhs_seed = np.zeros((ensemble, n_kick, n_lag))
    rhs_seed = np.zeros((ensemble, n_kick, n_lag))
    noe_seed = np.zeros((ensemble, n_kick, n_lag))
    dft_seed = np.zeros((ensemble, n_kick, n_lag))
    crn_max_rel = np.zeros((ensemble, n_kick))

    def _kicked_curve(w0, v0, rho, idx_matrix, x, y):
        ww, vv = apply_exact_rescaling(w0, v0, rho)
        out = np.zeros(n_lag)
        out[0] = noether_potential(ww, vv)
        for lag in range(1, n_lag):
            g_w, g_v = batch_mean_grads(ww, vv, x[idx_matrix[lag - 1]], y[idx_matrix[lag - 1]])
            ww, vv = ww - lr * g_w, vv - lr * g_v
            out[lag] = noether_potential(ww, vv)
        return out

    def _lhs_probe(w0, v0, idx_matrix, x, y):
        d_h = (_kicked_curve(w0, v0, +h, idx_matrix, x, y)
               - _kicked_curve(w0, v0, -h, idx_matrix, x, y)) / (2.0 * h)
        d_h2 = (_kicked_curve(w0, v0, +0.5 * h, idx_matrix, x, y)
                - _kicked_curve(w0, v0, -0.5 * h, idx_matrix, x, y)) / h
        return (4.0 * d_h2 - d_h) / 3.0

    def _rhs_probe(w0, v0, idx_matrix, x, y):
        W = [w0]
        V = [v0]
        D_w = []
        D_v = []
        for r in range(max_lag):
            dw, dv, w1, v1 = one_step_defect(W[r], V[r], x[idx_matrix[r]], y[idx_matrix[r]], lr)
            D_w.append(dw)
            D_v.append(dv)
            W.append(w1)
            V.append(v1)
        noe = np.zeros(n_lag)
        dft = np.zeros(n_lag)
        for lag in range(n_lag):
            noe[lag] = orbit_norm_sq(W[lag], V[lag])
            acc = 0.0
            wa, wb = W[lag].copy(), -V[lag].copy()
            for r in range(lag - 1, -1, -1):
                acc += -(float(np.sum(D_w[r] * wa)) + float(np.dot(D_v[r], wb)))
                if r > 0:
                    wa, wb = sgd_map_jvp(W[r], V[r], x[idx_matrix[r]], y[idx_matrix[r]], lr, wa, wb)
            dft[lag] = acc
        return noe + dft, noe, dft

    iterator = range(ensemble)
    if show_progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, desc="mlp closure", leave=False)
    for seed in iterator:
        x, y = teacher_dataset(SEED_CL_DATA + seed, cfg["train_size"], cfg["dim"],
                               cfg["teacher_hidden"], cfg["target_scale"])
        batches = batch_indices(SEED_CL_BATCH + seed, steps, cfg["train_size"], batch_size)
        w, v = initial_params(SEED_CL_INIT + seed, cfg["hidden"], cfg["dim"], cfg["init_scale"])

        checkpoint_states: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for k in range(max(kick_steps)):
            if k in kick_steps:
                checkpoint_states[k] = (w.copy(), v.copy())
            g_w, g_v = batch_mean_grads(w, v, x[batches[k]], y[batches[k]])
            w, v = w - lr * g_w, v - lr * g_v
        if max(kick_steps) in kick_steps:
            checkpoint_states[max(kick_steps)] = (w.copy(), v.copy())

        for j, k0 in enumerate(kick_steps):
            w0, v0 = checkpoint_states[k0]
            rng_lhs = np.random.default_rng(SEED_CL_LHS + 1000 * seed + j)
            rng_rhs = np.random.default_rng(SEED_CL_RHS + 1000 * seed + j)

            lhs_vals = np.zeros((probes_lhs, n_lag))
            for p in range(probes_lhs):
                idx_matrix = rng_lhs.integers(0, x.shape[0], size=(max_lag, batch_size))
                lhs_vals[p] = _lhs_probe(w0, v0, idx_matrix, x, y)
            lhs_seed[seed, j] = lhs_vals.mean(axis=0)

            rhs_vals = np.zeros((probes_rhs, n_lag))
            noe_vals = np.zeros((probes_rhs, n_lag))
            dft_vals = np.zeros((probes_rhs, n_lag))
            for p in range(probes_rhs):
                idx_matrix = rng_rhs.integers(0, x.shape[0], size=(max_lag, batch_size))
                rhs_vals[p], noe_vals[p], dft_vals[p] = _rhs_probe(w0, v0, idx_matrix, x, y)
            rhs_seed[seed, j] = rhs_vals.mean(axis=0)
            noe_seed[seed, j] = noe_vals.mean(axis=0)
            dft_seed[seed, j] = dft_vals.mean(axis=0)

            idx_crn = np.random.default_rng(SEED_CL_CRN + 1000 * seed + j).integers(
                0, x.shape[0], size=(max_lag, batch_size))
            lhs_crn = _lhs_probe(w0, v0, idx_crn, x, y)
            rhs_crn, _, _ = _rhs_probe(w0, v0, idx_crn, x, y)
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

    out = out_root / "data" / "nonlinear_mlp" / "response_closure"
    out.mkdir(parents=True, exist_ok=True)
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
    save_dataframe(out / "series.csv", pd.DataFrame(rows))
    save_npz(out / "arrays.npz", lhs_seed=lhs_seed, rhs_seed=rhs_seed, noe_seed=noe_seed,
             dft_seed=dft_seed, crn_max_rel=crn_max_rel)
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
    save_json(out / "meta.json", {**cfg, **summary})
    return data
