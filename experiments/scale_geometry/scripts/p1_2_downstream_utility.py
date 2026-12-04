"""P1-2: does controlling the rescaling channel C give a downstream benefit?

The manuscript's controllers (DWC-F et al., Sec. 6/defect_control) are so far
"intervention-level" tests: they suppress the measured symmetry-channel drift
Delta C_k/eta but no experiment shows that suppressing that drift matters for
anything else. This script tests the natural downstream candidate raised in
Sec. "scale-specialization": per-layer effective step size / scale
conditioning under weight decay.

Model: same diagonal two-block regression benchmark as
experiments/scale_geometry (a,b in R^dim, prediction = x . (a*b)), trained
with SGD + weight decay. C = 0.5(||a||^2 - ||b||^2) is the Noether potential
of the rescaling symmetry a -> e^rho a, b -> e^-rho b (broken only by weight
decay + the minibatch-gradient explicit/stochastic drift terms already
characterized in exact_geometry_benchmark.py). DWC-F (defect_control/
controllers.py) feeds back an EMA of the measured drift Delta C_k/eta along
the orbit tangent and applies a compensating rescaling step.

Paired comparison, same seed / dataset / batch stream / initialization for
SGD+wd and SGD+wd+DWC-F, swept over weight-decay values. Downstream stability
quantities: within-run tail (late-training) variability of the
effective-learning-rate proxy eta_eff = 0.5*eta*(1/||a||^2 + 1/||b||^2) and of
the log-norm-ratio log(||a||^2/||b||^2), plus final loss (must stay
~unchanged: orbit motion under the rescaling symmetry does not change the
prediction x.(a*b) to leading order).

Additive / read-only reuse of experiments/scale_geometry and
experiments/defect_control source (imported, not modified). Writes only to
data/scale_geometry/downstream_utility/. Does not touch any .tex file,
make_numbers.py, or sync_outputs.py.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
SCALE_GEOMETRY_SRC = REPO_ROOT / "experiments" / "scale_geometry" / "src"
DEFECT_CONTROL_SRC = REPO_ROOT / "experiments" / "defect_control" / "src"
for p in (SCALE_GEOMETRY_SRC, DEFECT_CONTROL_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sgd_wti_implications_scale_regime.exact_geometry_benchmark import (  # noqa: E402
    apply_exact_rescaling,
    batch_indices,
    fixed_dataset,
    full_loss,
    initial_two_block,
    minibatch_stats,
    noether_potential,
    orbit_norm,
    single_target,
)
from sgd_wti_sec6_dwc.controllers import dwc_f_scalar_control  # noqa: E402

OUT_DIR = REPO_ROOT / "data" / "scale_geometry" / "downstream_utility"

# ----------------------------------------------------------------------------
# Protocol configuration. Seed families are disjoint from every other lane in
# the repository (scale_geometry uses 1000-3999+seed offsets; defect_control
# uses 31000-34999+seed offsets). This lane uses 81000-84999+seed.
# ----------------------------------------------------------------------------
DIM = 48
TRAIN_SIZE = 4096
STEPS = 960
BATCH_SIZE = 24
ENSEMBLE = 48
INIT_SCALE = 0.18
TARGET_SCALE = 0.80
ORBIT_RHO_INIT = 1.15
BASE_LR = 0.045
WD_SWEEP = (2.0e-4, 8.0e-4, 2.0e-3)
DIVERGENCE_THRESHOLD = 1.0e7

# DWC-F controller hyperparameters (matches defect_control AlgorithmConfig
# defaults: beta=0.90, eps=1e-8, control_clip=5.0; alpha swept for a small
# robustness check, trajectory_alpha=1.0 is the primary comparison).
DWC_BETA = 0.90
DWC_EPS = 1.0e-8
DWC_CONTROL_CLIP = 5.0
ALPHA_PRIMARY = 1.0
ALPHA_GRID = (0.5, 1.0, 2.0)

TAIL_FRACTION = 0.25

METHOD_SGD_WD = "sgd_wd"
METHOD_DWC_F = "sgd_wd_dwcf"


def _safe_norm_sq(x: np.ndarray) -> float:
    return float(np.dot(x, x) + 1.0e-12)


def _log_ratio(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.log(np.dot(a, a) + 1.0e-12) - np.log(np.dot(b, b) + 1.0e-12))


def _effective_lr_proxy(a: np.ndarray, b: np.ndarray, lr: float) -> float:
    return 0.5 * lr * (1.0 / _safe_norm_sq(a) + 1.0 / _safe_norm_sq(b))


def run_one(
    x: np.ndarray,
    y: np.ndarray,
    batches: np.ndarray,
    a0: np.ndarray,
    b0: np.ndarray,
    lr: float,
    wd: float,
    method: str,
    alpha: float,
) -> Dict:
    """Run SGD+wd (method='sgd_wd') or SGD+wd+DWC-F (method='sgd_wd_dwcf').

    DWC-F control is applied exactly as in defect_control/experiments.py's
    _update_two_block: an EMA of the measured one-step drift of C under the
    (uncontrolled) SGD+wd update feeds a scalar control u that adds a
    compensating rescaling a -> a - eta*u*a, b -> b + eta*u*b. Because that
    total measured drift already contains the deterministic weight-decay
    piece -wd(2-eta*wd)*C plus the stochastic minibatch piece (exact
    decomposition, exact_geometry_benchmark.py), DWC-F acts on the full net
    drift, not only the stochastic part.
    """
    a, b = a0.copy(), b0.copy()
    steps = batches.shape[0]
    c0 = noether_potential(a, b)
    log_ratio0 = _log_ratio(a, b)

    eff_lr = np.empty(steps, dtype=float)
    log_ratio = np.empty(steps, dtype=float)
    c_series = np.empty(steps, dtype=float)
    control_scalar = np.empty(steps, dtype=float)

    ema_defect_c = 0.0
    diverged = False
    last_step = steps

    for k in range(steps):
        idx = batches[k]
        xb, yb = x[idx], y[idx]
        ga, gb = minibatch_stats(a, b, xb, yb)

        c_curr = noether_potential(a, b)
        # Hypothetical hard SGD+wd step, used only to measure the drift signal
        # that DWC-F feeds back on (matches defect_control's convention of
        # measuring the drift of the *uncontrolled* update at the current
        # state, so the control law does not need to know its own effect).
        a_sgd = a - lr * (ga + wd * a)
        b_sgd = b - lr * (gb + wd * b)
        c_sgd = noether_potential(a_sgd, b_sgd)
        defect_c = float((c_sgd - c_curr) / lr)
        ema_defect_c = DWC_BETA * ema_defect_c + (1.0 - DWC_BETA) * defect_c

        orbit_sq = orbit_norm(a, b)
        if method == METHOD_DWC_F:
            u = dwc_f_scalar_control(ema_defect_c, orbit_sq, alpha, DWC_EPS, DWC_CONTROL_CLIP)
        else:
            u = 0.0

        a_next = a - lr * ga - lr * wd * a - lr * u * a
        b_next = b - lr * gb - lr * wd * b + lr * u * b

        eff_lr[k] = _effective_lr_proxy(a, b, lr)
        log_ratio[k] = _log_ratio(a, b)
        c_series[k] = c_curr
        control_scalar[k] = u

        a, b = a_next, b_next
        if (not np.isfinite(a).all()) or (not np.isfinite(b).all()) or orbit_norm(a, b) > DIVERGENCE_THRESHOLD:
            diverged = True
            last_step = k + 1
            eff_lr[last_step:] = np.nan
            log_ratio[last_step:] = np.nan
            c_series[last_step:] = np.nan
            control_scalar[last_step:] = np.nan
            break

    if diverged:
        return {
            "diverged": True,
            "final_loss": float("nan"),
            "final_log_ratio_excursion": float("nan"),
            "final_C_excursion": float("nan"),
            "tail_eff_lr_std": float("nan"),
            "tail_eff_lr_excursion": float("nan"),
            "tail_log_ratio_std": float("nan"),
            "tail_log_ratio_excursion": float("nan"),
            "tail_C_std": float("nan"),
            "mean_abs_control_scalar": float("nan"),
        }

    tail_n = max(8, int(round(TAIL_FRACTION * steps)))
    tail_eff = eff_lr[-tail_n:]
    tail_lr_ratio = log_ratio[-tail_n:]
    tail_c = c_series[-tail_n:]

    final_log_ratio = _log_ratio(a, b)
    final_c = noether_potential(a, b)

    return {
        "diverged": False,
        "final_loss": float(full_loss(a, b, x, y, wd)),
        "final_log_ratio_excursion": float(abs(final_log_ratio - log_ratio0)),
        "final_C_excursion": float(abs(final_c - c0)),
        "tail_eff_lr_std": float(np.std(tail_eff, ddof=1)),
        "tail_eff_lr_excursion": float(np.max(tail_eff) - np.min(tail_eff)),
        "tail_log_ratio_std": float(np.std(tail_lr_ratio, ddof=1)),
        "tail_log_ratio_excursion": float(np.max(tail_lr_ratio) - np.min(tail_lr_ratio)),
        "tail_C_std": float(np.std(tail_c, ddof=1)),
        "mean_abs_control_scalar": float(np.nanmean(np.abs(control_scalar))),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = single_target(DIM, TARGET_SCALE)
    rows: List[Dict] = []
    t0 = time.perf_counter()

    for seed in range(ENSEMBLE):
        x, y = fixed_dataset(81000 + seed, TRAIN_SIZE, DIM, target)
        a0, b0 = initial_two_block(82000 + seed, DIM, INIT_SCALE)
        a0, b0 = apply_exact_rescaling(a0, b0, ORBIT_RHO_INIT)
        for wd in WD_SWEEP:
            batches = batch_indices(83000 + seed + int(round(wd * 1.0e6)), STEPS, TRAIN_SIZE, BATCH_SIZE)
            # Primary comparison at alpha=1.0.
            for method in (METHOD_SGD_WD, METHOD_DWC_F):
                res = run_one(x, y, batches, a0, b0, BASE_LR, wd, method, ALPHA_PRIMARY)
                rows.append({
                    "seed": seed,
                    "weight_decay": wd,
                    "method": method,
                    "alpha": ALPHA_PRIMARY,
                    **res,
                })
            # Alpha robustness sweep for DWC-F only (baseline is alpha-free).
            for alpha in ALPHA_GRID:
                if abs(alpha - ALPHA_PRIMARY) < 1.0e-12:
                    continue
                res = run_one(x, y, batches, a0, b0, BASE_LR, wd, METHOD_DWC_F, alpha)
                rows.append({
                    "seed": seed,
                    "weight_decay": wd,
                    "method": METHOD_DWC_F,
                    "alpha": alpha,
                    **res,
                })

    elapsed = time.perf_counter() - t0
    seed_df = pd.DataFrame(rows)
    seed_df.to_csv(OUT_DIR / "seed_metrics.csv", index=False)

    # ---- Paired summary at the primary alpha ------------------------------
    primary = seed_df[seed_df["alpha"] == ALPHA_PRIMARY].copy()
    metrics = [
        "tail_eff_lr_std",
        "tail_eff_lr_excursion",
        "tail_log_ratio_std",
        "tail_log_ratio_excursion",
        "final_log_ratio_excursion",
        "final_C_excursion",
        "final_loss",
    ]

    from scipy import stats as sstats

    summary_rows = []
    paired_rows = []
    for wd in WD_SWEEP:
        sub = primary[primary["weight_decay"] == wd]
        base = sub[sub["method"] == METHOD_SGD_WD].set_index("seed")
        ctrl = sub[sub["method"] == METHOD_DWC_F].set_index("seed")
        common = base.index.intersection(ctrl.index)
        base = base.loc[common]
        ctrl = ctrl.loc[common]
        both_ok = (~base["diverged"]) & (~ctrl["diverged"])
        base = base[both_ok]
        ctrl = ctrl[both_ok]
        n = len(base)
        for metric in metrics:
            b_vals = base[metric].to_numpy(dtype=float)
            c_vals = ctrl[metric].to_numpy(dtype=float)
            ratio = c_vals / b_vals
            log_ratio_paired = np.log(ratio)
            n_less = int(np.sum(c_vals < b_vals))
            sign_p = float(sstats.binomtest(n_less, n, 0.5).pvalue) if n > 0 else float("nan")
            try:
                wilcoxon_p = float(sstats.wilcoxon(b_vals, c_vals).pvalue) if n >= 6 and not np.allclose(b_vals, c_vals) else float("nan")
            except ValueError:
                wilcoxon_p = float("nan")
            rng = np.random.default_rng(12345)
            n_boot = 5000
            boot_means = np.empty(n_boot, dtype=float)
            idx_all = np.arange(n)
            for bi in range(n_boot):
                samp = rng.choice(idx_all, size=n, replace=True)
                boot_means[bi] = np.mean(log_ratio_paired[samp])
            ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
            summary_rows.append({
                "weight_decay": wd,
                "metric": metric,
                "n_paired_seeds": n,
                "mean_sgd_wd": float(np.mean(b_vals)),
                "mean_dwc_f": float(np.mean(c_vals)),
                "mean_ratio_dwcf_over_sgd": float(np.mean(ratio)),
                "median_ratio_dwcf_over_sgd": float(np.median(ratio)),
                "mean_log_ratio": float(np.mean(log_ratio_paired)),
                "log_ratio_ci95_lo": float(ci_lo),
                "log_ratio_ci95_hi": float(ci_hi),
                "frac_seeds_dwcf_lower": float(n_less / n) if n > 0 else float("nan"),
                "sign_test_p": sign_p,
                "wilcoxon_p": wilcoxon_p,
            })
        paired_rows.append({
            "weight_decay": wd,
            "n_common_seeds": len(common),
            "n_both_converged": int(both_ok.sum()),
            "divergence_rate_sgd_wd": float(base["diverged"].mean()) if len(base) else float("nan"),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "paired_summary.csv", index=False)

    # ---- Alpha robustness (DWC-F tail_eff_lr_std ratio vs sgd_wd, pooled wd) --
    alpha_rows = []
    for alpha in ALPHA_GRID:
        for wd in WD_SWEEP:
            base = primary[(primary["weight_decay"] == wd) & (primary["method"] == METHOD_SGD_WD)].set_index("seed")
            ctrl = seed_df[(seed_df["weight_decay"] == wd) & (seed_df["method"] == METHOD_DWC_F) & (seed_df["alpha"] == alpha)].set_index("seed")
            common = base.index.intersection(ctrl.index)
            base_c = base.loc[common]
            ctrl_c = ctrl.loc[common]
            ok = (~base_c["diverged"]) & (~ctrl_c["diverged"])
            base_c = base_c[ok]
            ctrl_c = ctrl_c[ok]
            if len(base_c) == 0:
                continue
            ratio = ctrl_c["tail_eff_lr_std"].to_numpy(dtype=float) / base_c["tail_eff_lr_std"].to_numpy(dtype=float)
            alpha_rows.append({
                "alpha": alpha,
                "weight_decay": wd,
                "n": len(base_c),
                "mean_ratio_tail_eff_lr_std": float(np.mean(ratio)),
                "mean_ratio_tail_log_ratio_std": float(np.mean(
                    ctrl_c["tail_log_ratio_std"].to_numpy(dtype=float) / base_c["tail_log_ratio_std"].to_numpy(dtype=float)
                )),
                "mean_final_loss_gap": float(np.mean(ctrl_c["final_loss"].to_numpy(dtype=float) - base_c["final_loss"].to_numpy(dtype=float))),
                "divergence_rate_dwcf": float(ctrl["diverged"].mean()),
            })
    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(OUT_DIR / "alpha_robustness.csv", index=False)

    manifest = {
        "protocol": "P1-2 downstream utility of DWC-F: effective-LR / log-ratio stability under weight decay",
        "dim": DIM,
        "train_size": TRAIN_SIZE,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "ensemble": ENSEMBLE,
        "init_scale": INIT_SCALE,
        "target_scale": TARGET_SCALE,
        "orbit_rho_init": ORBIT_RHO_INIT,
        "base_lr": BASE_LR,
        "wd_sweep": list(WD_SWEEP),
        "dwc_beta": DWC_BETA,
        "dwc_eps": DWC_EPS,
        "dwc_control_clip": DWC_CONTROL_CLIP,
        "alpha_primary": ALPHA_PRIMARY,
        "alpha_grid": list(ALPHA_GRID),
        "tail_fraction": TAIL_FRACTION,
        "seed_family": "81000/82000/83000 + seed (disjoint from scale_geometry [1000-3999] and defect_control [31000-34999])",
        "elapsed_sec": elapsed,
        "paired_seed_counts": paired_rows,
    }
    with open(OUT_DIR / "protocol_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done in {elapsed:.1f}s. Wrote {OUT_DIR}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
