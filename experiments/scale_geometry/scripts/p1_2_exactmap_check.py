"""P1-2 addendum: is the DWC-F loss cost a linearization artifact?

DWC-F (defect_control/controllers.py, and the primary p1_2_downstream_utility
lane) applies its correction as an *additive* surrogate for the rescaling
flow: a -> a - eta*u*a, b -> b + eta*u*b. That is a first-order (Euler)
approximation to the exact one-parameter rescaling map a -> a*exp(-eta*u),
b -> b*exp(+eta*u), which preserves the product a*b (hence the prediction
x.(a*b) and the MSE loss) exactly. The additive surrogate preserves a*b only
to O((eta*u)^2): (a-eta*u*a)(b+eta*u*b) = ab*(1-(eta*u)^2).

This script re-runs the SGD+wd+DWC-F lane with the control applied via the
EXACT multiplicative map instead, using the identical measured control signal
u (same EMA drift measurement, same controller law/gain/clip), same paired
seeds/batches/wd sweep as p1_2_downstream_utility.py. If the final-loss cost
found there is a linearization artifact, it should vanish (to floating-point
precision) under the exact map while the downstream stabilization benefit
(tail eta_eff / log-ratio variance reduction) is preserved.

Additive / read-only reuse; writes only to
data/scale_geometry/downstream_utility/exactmap_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_2_downstream_utility as base  # noqa: E402

from sgd_wti_sec6_dwc.controllers import dwc_f_scalar_control  # noqa: E402
from sgd_wti_implications_scale_regime.exact_geometry_benchmark import (  # noqa: E402
    noether_potential,
    orbit_norm,
    full_loss,
)


def run_exact_map(x, y, batches, a0, b0, lr, wd, alpha) -> Dict:
    a, b = a0.copy(), b0.copy()
    steps = batches.shape[0]
    c0 = base.noether_potential(a, b)
    log_ratio0 = base._log_ratio(a, b)

    eff_lr = np.empty(steps, dtype=float)
    log_ratio = np.empty(steps, dtype=float)

    ema_defect_c = 0.0
    diverged = False

    for k in range(steps):
        idx = batches[k]
        xb, yb = x[idx], y[idx]
        ga, gb = base.minibatch_stats(a, b, xb, yb)

        c_curr = noether_potential(a, b)
        a_sgd = a - lr * (ga + wd * a)
        b_sgd = b - lr * (gb + wd * b)
        c_sgd = noether_potential(a_sgd, b_sgd)
        defect_c = float((c_sgd - c_curr) / lr)
        ema_defect_c = base.DWC_BETA * ema_defect_c + (1.0 - base.DWC_BETA) * defect_c

        orbit_sq = orbit_norm(a, b)
        u = dwc_f_scalar_control(ema_defect_c, orbit_sq, alpha, base.DWC_EPS, base.DWC_CONTROL_CLIP)

        # Exact multiplicative rescaling applied on top of the SGD+wd step,
        # using the identical measured control scalar u (same controller law,
        # same gain, same clip) -- only the application rule differs.
        fac = np.exp(-lr * u)
        a_next = a_sgd * fac
        b_next = b_sgd / fac

        eff_lr[k] = base._effective_lr_proxy(a, b, lr)
        log_ratio[k] = base._log_ratio(a, b)

        a, b = a_next, b_next
        if (not np.isfinite(a).all()) or (not np.isfinite(b).all()) or orbit_norm(a, b) > base.DIVERGENCE_THRESHOLD:
            diverged = True
            break

    if diverged:
        return {"diverged": True}

    tail_n = max(8, int(round(base.TAIL_FRACTION * steps)))
    final_log_ratio = base._log_ratio(a, b)
    return {
        "diverged": False,
        "final_loss": float(full_loss(a, b, x, y, wd)),
        "final_log_ratio_excursion": float(abs(final_log_ratio - log_ratio0)),
        "tail_eff_lr_std": float(np.std(eff_lr[-tail_n:], ddof=1)),
        "tail_log_ratio_std": float(np.std(log_ratio[-tail_n:], ddof=1)),
    }


def main() -> None:
    target = base.single_target(base.DIM, base.TARGET_SCALE)
    rows: List[Dict] = []
    for seed in range(base.ENSEMBLE):
        x, y = base.fixed_dataset(81000 + seed, base.TRAIN_SIZE, base.DIM, target)
        a0, b0 = base.initial_two_block(82000 + seed, base.DIM, base.INIT_SCALE)
        a0, b0 = base.apply_exact_rescaling(a0, b0, base.ORBIT_RHO_INIT)
        for wd in base.WD_SWEEP:
            batches = base.batch_indices(83000 + seed + int(round(wd * 1.0e6)), base.STEPS, base.TRAIN_SIZE, base.BATCH_SIZE)
            res_add = base.run_one(x, y, batches, a0, b0, base.BASE_LR, wd, base.METHOD_DWC_F, base.ALPHA_PRIMARY)
            res_exact = run_exact_map(x, y, batches, a0, b0, base.BASE_LR, wd, base.ALPHA_PRIMARY)
            res_sgd = base.run_one(x, y, batches, a0, b0, base.BASE_LR, wd, base.METHOD_SGD_WD, base.ALPHA_PRIMARY)
            rows.append({
                "seed": seed,
                "weight_decay": wd,
                "sgd_wd_final_loss": res_sgd["final_loss"],
                "dwcf_additive_final_loss": res_add["final_loss"],
                "dwcf_exact_final_loss": res_exact.get("final_loss", float("nan")),
                "sgd_wd_tail_eff_lr_std": res_sgd["tail_eff_lr_std"],
                "dwcf_additive_tail_eff_lr_std": res_add["tail_eff_lr_std"],
                "dwcf_exact_tail_eff_lr_std": res_exact.get("tail_eff_lr_std", float("nan")),
                "sgd_wd_tail_log_ratio_std": res_sgd["tail_log_ratio_std"],
                "dwcf_additive_tail_log_ratio_std": res_add["tail_log_ratio_std"],
                "dwcf_exact_tail_log_ratio_std": res_exact.get("tail_log_ratio_std", float("nan")),
                "dwcf_exact_diverged": res_exact.get("diverged", False),
            })
    df = pd.DataFrame(rows)
    out = base.OUT_DIR / "exactmap_check.csv"
    df.to_csv(out, index=False)

    print(df.groupby("weight_decay")[[
        "sgd_wd_final_loss", "dwcf_additive_final_loss", "dwcf_exact_final_loss",
        "sgd_wd_tail_eff_lr_std", "dwcf_additive_tail_eff_lr_std", "dwcf_exact_tail_eff_lr_std",
        "sgd_wd_tail_log_ratio_std", "dwcf_additive_tail_log_ratio_std", "dwcf_exact_tail_log_ratio_std",
    ]].mean().to_string())

    for wd in base.WD_SWEEP:
        sub = df[df["weight_decay"] == wd]
        gap_add = (sub["dwcf_additive_final_loss"] - sub["sgd_wd_final_loss"]).mean()
        gap_exact = (sub["dwcf_exact_final_loss"] - sub["sgd_wd_final_loss"]).mean()
        print(f"wd={wd}: mean final-loss gap additive={gap_add:.6f} exact={gap_exact:.6f}")


if __name__ == "__main__":
    main()
