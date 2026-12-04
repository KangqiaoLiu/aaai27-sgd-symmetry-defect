"""Drift-level separation of the exact finite-step law from the second-order
continuum correction, on a quartic Noether potential.

On the quadratic Noether potentials used elsewhere, per-sample orthogonality
truncates the exact drift law at second order, so the exact conditional
expectation coincides with the second-order-corrected continuum prediction
(the modified-flow / implicit-gradient-regularization term plus the diffusion
noise term).  This lane removes that degeneracy.  The nonlinear per-sample
generators X_beta(a, b) = (w o a, -w o b), w_i = 1 + (beta/2)(a_i^2 - b_i^2),
are gradient fields: X_beta = grad C_beta with the quartic Noether potential

    C_beta = sum_i [ (1/2)(a_i^2 - b_i^2) + (beta/8)(a_i^2 - b_i^2)^2 ].

Because C_beta is quartic, the exact one-step increment carries genuine third-
and fourth-order terms,

    Delta C = -eta X_beta . g_B + (eta^2/2) D2C[g,g] - (eta^3/6) D3C[g,g,g]
              + (eta^4/24) D4C[g,g,g,g]   (exact; the O(eta) term vanishes
                                           per batch by per-sample symmetry),

so three prediction levels separate at the drift level:

  noise-only     (eta/2S) tr(Sigma D2C)                       [diffusion noise term]
  second-order   (eta/2) E_B[g^T D2C g]                       [= SME/IGR correction + noise]
  exact          second-order - (eta^2/6) E_B[D3C[g^3]]
                              + (eta^3/24) E_B[D4C[g^4]]

All three are evaluated in closed form at every visited state: the batch-mean
moments E_B[p^r q^s] (r+s <= 4) of the per-coordinate mean gradients follow
from per-sample raw moments over the training set through the exact set-
partition formulas for means of S i.i.d. draws (sampling with replacement).
At beta = 0 the potential is quadratic and the exact level reduces to the
second-order level identically -- a built-in control.
"""
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .benchmarks import (
    apply_exact_rescaling,
    batch_indices,
    fixed_dataset,
    initial_two_block,
    minibatch_two_block_gradients,
    per_sample_two_block_gradients,
    single_target,
)
from .io_utils import save_dataframe, save_json, save_npz

# Seed family disjoint from every other lane in this repository.
SEED_EX_DATA, SEED_EX_BATCH, SEED_EX_INIT = 56000, 57000, 58000


def quartic_potential(a: np.ndarray, b: np.ndarray, beta: float) -> float:
    u = a * a - b * b
    return float(0.5 * u.sum() + (beta / 8.0) * (u * u).sum())


def _set_partitions(items: List[int]):
    if len(items) == 1:
        yield [items]
        return
    first, rest = items[0], items[1:]
    for smaller in _set_partitions(rest):
        for i, block in enumerate(smaller):
            yield smaller[:i] + [[first] + block] + smaller[i + 1:]
        yield [[first]] + smaller


def batch_mean_moment(m: Dict[Tuple[int, int], np.ndarray], r: int, s: int, S: int) -> np.ndarray:
    """E[p^r q^s] for the coordinates of the mean of S i.i.d. draws, from the
    per-sample raw joint moments m[(j, k)] = E_z[x^j y^k] (arrays over
    coordinates), via the exact set-partition expansion."""
    k = r + s
    labels = ["a"] * r + ["b"] * s
    total = None
    for part in _set_partitions(list(range(k))):
        n_blocks = len(part)
        falling = 1.0
        for j in range(n_blocks):
            falling *= (S - j)
        term = falling * np.ones_like(m[(1, 0)])
        for block in part:
            j = sum(1 for t in block if labels[t] == "a")
            term = term * m[(j, len(block) - j)]
        total = term if total is None else total + term
    return total / float(S ** k)


def _per_sample_moments(g_a: np.ndarray, g_b: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """Raw joint moments m[(j,k)] = mean_z g_a^j g_b^k per coordinate, j+k<=4."""
    m: Dict[Tuple[int, int], np.ndarray] = {}
    for j in range(5):
        for k in range(5 - j):
            if j + k == 0:
                continue
            m[(j, k)] = (g_a ** j * g_b ** k).mean(axis=0)
    return m


def predictions_at_state(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray,
                         lr: float, batch_size: int, beta: float) -> Dict[str, float]:
    """The three prediction levels for E[Delta C_beta | theta]/eta."""
    u = a * a - b * b
    w = 1.0 + 0.5 * beta * u
    # second-derivative 2x2 blocks per coordinate
    caa = w + beta * a * a
    cab = -beta * a * b
    cbb = -w + beta * b * b
    # third derivatives
    caaa, caab, cabb, cbbb = 3.0 * beta * a, -beta * b, -beta * a, 3.0 * beta * b

    g_a, g_b = per_sample_two_block_gradients(a, b, x, y)
    ga_bar = g_a.mean(axis=0)
    gb_bar = g_b.mean(axis=0)
    m = _per_sample_moments(g_a, g_b)
    S = batch_size

    E = {}
    for (r, s) in [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), (4, 0), (2, 2), (0, 4)]:
        E[(r, s)] = batch_mean_moment(m, r, s, S)

    # population covariance blocks (1/n normalization)
    sig_aa = m[(2, 0)] - ga_bar ** 2
    sig_ab = m[(1, 1)] - ga_bar * gb_bar
    sig_bb = m[(0, 2)] - gb_bar ** 2

    noise_only = 0.5 * lr / S * float((caa * sig_aa + 2.0 * cab * sig_ab + cbb * sig_bb).sum())
    quad = float((caa * E[(2, 0)] + 2.0 * cab * E[(1, 1)] + cbb * E[(0, 2)]).sum())
    second_order = 0.5 * lr * quad
    cubic = float((caaa * E[(3, 0)] + 3.0 * caab * E[(2, 1)]
                   + 3.0 * cabb * E[(1, 2)] + cbbb * E[(0, 3)]).sum())
    quartic = 3.0 * beta * float((E[(4, 0)] - 2.0 * E[(2, 2)] + E[(0, 4)]).sum())
    exact = second_order - (lr ** 2 / 6.0) * cubic + (lr ** 3 / 24.0) * quartic
    return {"noise_only": noise_only, "second_order": second_order, "exact": exact}


def one_step_conditional_mc(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray,
                            lr: float, batch_size: int, beta: float, n_probes: int,
                            rng: np.random.Generator) -> Tuple[float, float]:
    """Monte-Carlo estimate of E[Delta C_beta | theta]/eta over fresh probe
    batches, with its standard error.  One step from a fixed state, so any
    step size is admissible regardless of trajectory stability."""
    g_a, g_b = per_sample_two_block_gradients(a, b, x, y)
    c0 = quartic_potential(a, b, beta)
    n = x.shape[0]
    vals = np.empty(n_probes)
    chunk = 20000
    for lo in range(0, n_probes, chunk):
        hi = min(lo + chunk, n_probes)
        idx = rng.integers(0, n, size=(hi - lo, batch_size))
        pa = g_a[idx].mean(axis=1)
        pb = g_b[idx].mean(axis=1)
        an = a[None, :] - lr * pa
        bn = b[None, :] - lr * pb
        un = an * an - bn * bn
        cn = 0.5 * un.sum(axis=1) + (beta / 8.0) * (un * un).sum(axis=1)
        vals[lo:hi] = (cn - c0) / lr
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(n_probes))


def run_exactness_onestep(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> pd.DataFrame:
    """One-step conditional-mean test at checkpoint states: the exact law
    against the second-order continuum level, across a step-size grid that
    reaches beyond the trajectory-stable range (admissible for a single step).
    The gap is the pure discreteness correction (eta^3 beta/8) E[kappa^2]."""
    dim, batch_size = cfg["dim"], cfg["batch_size"]
    ensemble, beta = cfg["ensemble"], cfg["beta"]
    eta_grid = [float(e) for e in cfg["onestep_eta_grid"]]
    n_probes = int(cfg["n_probes"])
    warm_steps, warm_lr = int(cfg["warm_steps"]), float(cfg["warm_lr"])
    target = single_target(dim, cfg["target_scale"])

    rows: List[Dict[str, float]] = []
    per_seed = {lr: [] for lr in eta_grid}
    iterator = range(ensemble)
    if show_progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, desc="exactness one-step", leave=False)
    for seed in iterator:
        x, y = fixed_dataset(SEED_EX_DATA + seed, cfg["train_size"], dim, target)
        batches = batch_indices(SEED_EX_BATCH + seed, warm_steps, cfg["train_size"], batch_size)
        a, b = initial_two_block(SEED_EX_INIT + seed, dim, cfg["init_scale"])
        a, b = apply_exact_rescaling(a, b, cfg["orbit_offset"])
        for k in range(warm_steps):
            _, _, ga, gb = minibatch_two_block_gradients(a, b, x[batches[k]], y[batches[k]])
            a, b = a - warm_lr * ga, b - warm_lr * gb
        rng = np.random.default_rng(59000 + seed)
        for lr in eta_grid:
            p = predictions_at_state(a, b, x, y, lr, batch_size, beta)
            mc, sem = one_step_conditional_mc(a, b, x, y, lr, batch_size, beta, n_probes, rng)
            per_seed[lr].append({
                "resid_second": mc - p["second_order"], "resid_exact": mc - p["exact"],
                "sem": sem, "gap_pred": p["exact"] - p["second_order"],
                "noise_only": p["noise_only"], "second": p["second_order"], "mc": mc,
            })
    for lr in eta_grid:
        rs = per_seed[lr]
        wts = np.array([1.0 / r["sem"] ** 2 for r in rs])
        z_sec = np.array([r["resid_second"] / r["sem"] for r in rs])
        z_ex = np.array([r["resid_exact"] / r["sem"] for r in rs])
        comb = lambda res: float(np.sum(wts * res) / np.sqrt(np.sum(wts)))
        rows.append({
            "eta": lr,
            "combined_z_second": comb(np.array([r["resid_second"] for r in rs])),
            "combined_z_exact": comb(np.array([r["resid_exact"] for r in rs])),
            "max_abs_z_exact": float(np.abs(z_ex).max()),
            "mean_gap_pred": float(np.mean([r["gap_pred"] for r in rs])),
            "mean_gap_measured": float(np.mean([r["resid_second"] for r in rs])),
            "mean_sem": float(np.mean([r["sem"] for r in rs])),
            "mean_second": float(np.mean([r["second"] for r in rs])),
            "mean_noise_only": float(np.mean([r["noise_only"] for r in rs])),
            "ensemble": len(rs),
            "n_probes": n_probes,
        })
    df = pd.DataFrame(rows)
    out = out_root / "data" / "fig7_exactness"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "onestep_summary.csv", df)
    return df


def run_exactness(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    dim, steps, batch_size = cfg["dim"], cfg["steps"], cfg["batch_size"]
    ensemble, beta, rho0 = cfg["ensemble"], cfg["beta"], cfg["orbit_offset"]
    eta_grid = [float(e) for e in cfg["eta_grid"]]
    target = single_target(dim, cfg["target_scale"])

    n_eta = len(eta_grid)
    cum_obs = np.full((n_eta, ensemble, steps), np.nan)
    cum_exact = np.full((n_eta, ensemble, steps), np.nan)
    cum_second = np.full((n_eta, ensemble, steps), np.nan)
    cum_noise = np.full((n_eta, ensemble, steps), np.nan)
    ident_resid = np.zeros((n_eta, ensemble))

    iterator = range(ensemble)
    if show_progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, desc="exactness", leave=False)
    for seed in iterator:
        x, y = fixed_dataset(SEED_EX_DATA + seed, cfg["train_size"], dim, target)
        for ei, lr in enumerate(eta_grid):
            batches = batch_indices(SEED_EX_BATCH + 1000 * ei + seed, steps, cfg["train_size"], batch_size)
            a, b = initial_two_block(SEED_EX_INIT + seed, dim, cfg["init_scale"])
            a, b = apply_exact_rescaling(a, b, rho0)
            c_curr = quartic_potential(a, b, beta)
            obs = np.zeros(steps)
            pred_e = np.zeros(steps)
            pred_s = np.zeros(steps)
            pred_n = np.zeros(steps)
            for k in range(steps):
                p = predictions_at_state(a, b, x, y, lr, batch_size, beta)
                pred_n[k], pred_s[k], pred_e[k] = p["noise_only"], p["second_order"], p["exact"]
                _, _, ga, gb = minibatch_two_block_gradients(a, b, x[batches[k]], y[batches[k]])
                # exact per-batch Taylor cross-check of the realized increment
                u = a * a - b * b
                wv = 1.0 + 0.5 * beta * u
                caa = wv + beta * a * a
                cab = -beta * a * b
                cbb = -wv + beta * b * b
                d2 = float((caa * ga ** 2 + 2 * cab * ga * gb + cbb * gb ** 2).sum())
                d3 = float(((3 * beta * a) * ga ** 3 + 3 * (-beta * b) * ga ** 2 * gb
                            + 3 * (-beta * a) * ga * gb ** 2 + (3 * beta * b) * gb ** 3).sum())
                d4 = 3.0 * beta * float(((ga ** 2 - gb ** 2) ** 2).sum())
                taylor = 0.5 * lr * d2 - (lr ** 2 / 6.0) * d3 + (lr ** 3 / 24.0) * d4
                a, b = a - lr * ga, b - lr * gb
                c_next = quartic_potential(a, b, beta)
                obs[k] = (c_next - c_curr) / lr
                ident_resid[ei, seed] = max(ident_resid[ei, seed],
                                            abs(obs[k] - taylor) / max(abs(taylor), 1e-12))
                c_curr = c_next
            cum_obs[ei, seed] = np.cumsum(obs)
            cum_exact[ei, seed] = np.cumsum(pred_e)
            cum_second[ei, seed] = np.cumsum(pred_s)
            cum_noise[ei, seed] = np.cumsum(pred_n)

    rows: List[Dict[str, float]] = []
    for ei, lr in enumerate(eta_grid):
        o, e, s, nn = cum_obs[ei], cum_exact[ei], cum_second[ei], cum_noise[ei]
        rmse_e = np.sqrt(((o - e) ** 2).mean(axis=1))
        rmse_s = np.sqrt(((o - s) ** 2).mean(axis=1))
        rmse_n = np.sqrt(((o - nn) ** 2).mean(axis=1))
        gap_end = (e - s)[:, -1]           # deterministic-level gap between predictions
        resid_s_end = (o - s)[:, -1]       # observed minus second-order
        resid_e_end = (o - e)[:, -1]       # observed minus exact
        n = ensemble
        rows.append({
            "eta": lr,
            "cum_obs_end": float(o[:, -1].mean()),
            "cum_exact_end": float(e[:, -1].mean()),
            "cum_second_end": float(s[:, -1].mean()),
            "cum_noise_end": float(nn[:, -1].mean()),
            "gap_exact_minus_second_end": float(gap_end.mean()),
            "resid_second_end_mean": float(resid_s_end.mean()),
            "resid_second_end_t": float(resid_s_end.mean() / (resid_s_end.std(ddof=1) / np.sqrt(n))),
            "resid_exact_end_mean": float(resid_e_end.mean()),
            "resid_exact_end_t": float(resid_e_end.mean() / (resid_e_end.std(ddof=1) / np.sqrt(n))),
            "exact_wins_vs_second": int((rmse_e < rmse_s).sum()),
            "rmse_ratio_exact_over_second_median": float(np.median(rmse_e / np.maximum(rmse_s, 1e-300))),
            "rmse_noise_median": float(np.median(rmse_n)),
            "ident_resid_max": float(ident_resid[ei].max()),
            "ensemble": n,
        })
    df = pd.DataFrame(rows)

    out = out_root / "data" / "fig7_exactness"
    out.mkdir(parents=True, exist_ok=True)
    save_dataframe(out / "summary.csv", df)
    save_npz(out / "arrays.npz", cum_obs=cum_obs, cum_exact=cum_exact,
             cum_second=cum_second, cum_noise=cum_noise, eta_grid=np.array(eta_grid),
             ident_resid=ident_resid)
    save_json(out / "meta.json", {**cfg, "rows": rows})
    return {"summary": df, "arrays": {"cum_obs": cum_obs, "cum_exact": cum_exact,
            "cum_second": cum_second, "cum_noise": cum_noise, "eta_grid": eta_grid}}
