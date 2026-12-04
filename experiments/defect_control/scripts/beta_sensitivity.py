"""EMA-coefficient sensitivity of DWC-F (reviewer question Q3).

Strictly paired SGD vs DWC-F (alpha = 1) on the manuscript control protocol,
sweeping the drift-signal EMA coefficient beta.  Writes
outputs/data/defect_control/beta_sensitivity.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sgd_wti_sec6_dwc.benchmarks import (  # noqa: E402
    apply_exact_rescaling, batch_indices, fixed_dataset, initial_two_block,
    minibatch_two_block_gradients, noether_potential, orbit_norm,
    single_target,
)
from sgd_wti_sec6_dwc.controllers import dwc_f_scalar_control  # noqa: E402

DIM, TRAIN, STEPS, BATCH, LR = 32, 4096, 640, 32, 0.025
ENSEMBLE, INIT_SCALE, TARGET_SCALE, RHO0 = 12, 0.20, 0.75, 1.0
ALPHA, EPS, CLIP = 1.0, 1.0e-8, 5.0
BETAS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99)

target = single_target(DIM, TARGET_SCALE)
rows = []
for seed in range(ENSEMBLE):
    x, y = fixed_dataset(31000 + seed, TRAIN, DIM, target)
    batches = batch_indices(32000 + seed, STEPS, TRAIN, BATCH)
    a0, b0 = initial_two_block(33000 + seed, DIM, INIT_SCALE)
    a0, b0 = apply_exact_rescaling(a0, b0, RHO0)
    c0 = noether_potential(a0, b0)

    def run(beta):
        a, b = a0.copy(), b0.copy()
        ema = 0.0
        auc = 0.0
        for k in range(STEPS):
            xb, yb = x[batches[k]], y[batches[k]]
            _, _, ga, gb = minibatch_two_block_gradients(a, b, xb, yb)
            c_curr = noether_potential(a, b)
            d = (noether_potential(a - LR * ga, b - LR * gb) - c_curr) / LR
            ema = beta * ema + (1.0 - beta) * d
            u = 0.0 if beta is None else dwc_f_scalar_control(ema, orbit_norm(a, b), ALPHA, EPS, CLIP)
            a = a - LR * ga - LR * u * a
            b = b - LR * gb + LR * u * b
            auc += abs(noether_potential(a, b) - c0)
        return auc / STEPS

    # SGD baseline: identical loop with u forced to zero.
    a, b = a0.copy(), b0.copy()
    auc_sgd = 0.0
    for k in range(STEPS):
        xb, yb = x[batches[k]], y[batches[k]]
        _, _, ga, gb = minibatch_two_block_gradients(a, b, xb, yb)
        a, b = a - LR * ga, b - LR * gb
        auc_sgd += abs(noether_potential(a, b) - c0)
    auc_sgd /= STEPS

    for beta in BETAS:
        rows.append({"seed": seed, "beta": beta, "auc_ratio": run(beta) / auc_sgd})

df = pd.DataFrame(rows)
out = df.groupby("beta", as_index=False)["auc_ratio"].mean()
out_dir = PROJECT_ROOT / "outputs" / "data" / "defect_control"
out_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(out_dir / "beta_sensitivity_seeds.csv", index=False)
out.to_csv(out_dir / "beta_sensitivity.csv", index=False)
print(out.to_string(index=False))
