"""Exact population moments for the quartic-potential lane.

The first version of this lane estimated E[kappa_i] from a probe stream.  That
stream's own sampling error (~0.5% at 40k probes) is larger than the O(eta^3)
term being tested (~1.6% of the second-order term), so the comparison was
dominated by prediction noise rather than by physics.

E[kappa_i] is available in closed form.  Per-sample gradients of a two-layer
ReLU net are rank one,

    g_W(z) = coef_z (x) x_z,   g_V(z) = e_z (x) act_z,

so for hidden neuron i

    ||g_{W_i}(z)||^2 = coef_z[i]^2 ||x_z||^2,
    ||g_{V_i}(z)||^2 = ||e_z||^2 act_z[i]^2,

and for a batch mean over S i.i.d. draws

    E ||ghat_{W_i}||^2 = ||gradL_{W_i}||^2 + tr(Sigma_{W_i}) / S,
    tr(Sigma_{W_i})    = E_z ||g_{W_i}(z)||^2 - ||gradL_{W_i}||^2.

Both are exact sums over the training set, so the second-order prediction level
carries no sampling error at all.  Only E[kappa^2], which multiplies the small
cubic term, is still estimated by sampling; its relative error therefore enters
the cubic term rather than the dominant one.
"""
from typing import Dict, Tuple

import numpy as np

from sgd_wti_realdata.benchmarks import error_signal, forward


def exact_kappa_moments(w: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray,
                        batch_size: int, loss: str = "squared") -> Dict[str, np.ndarray]:
    """Exact per-neuron E[kappa_i], its squared-full-gradient part, and its noise part.

    Returns dict with
      Ek        : E[kappa_i] for batch-mean gradients of size `batch_size`
      grad_part : ||gradL_{W_i}||^2 - ||gradL_{V_i}||^2
      noise_part: (tr Sigma_{W_i} - tr Sigma_{V_i}) / batch_size
    so that Ek = grad_part + noise_part exactly.
    """
    pre, act, f = forward(w, v, x)
    e = error_signal(f, y, loss)
    n = x.shape[0]

    # full-dataset mean gradients
    g_v = e.T @ act / n                      # (n_class, hidden)
    coef = (e @ v) * (pre > 0.0)             # (n, hidden)
    g_w = coef.T @ x / n                     # (hidden, dim)

    grad_w_sq = np.einsum("ij,ij->i", g_w, g_w)      # per hidden neuron
    grad_v_sq = np.einsum("ji,ji->i", g_v, g_v)

    # per-sample squared norms, exploiting the rank-one structure
    x_sq = np.einsum("ij,ij->i", x, x)               # (n,)
    e_sq = np.einsum("ij,ij->i", e, e)               # (n,)
    m2_w = (coef * coef).T @ x_sq / n                # E_z ||g_{W_i}(z)||^2
    m2_v = (act * act).T @ e_sq / n                  # E_z ||g_{V_i}(z)||^2

    tr_sigma_w = np.maximum(m2_w - grad_w_sq, 0.0)
    tr_sigma_v = np.maximum(m2_v - grad_v_sq, 0.0)

    grad_part = grad_w_sq - grad_v_sq
    noise_part = (tr_sigma_w - tr_sigma_v) / float(batch_size)
    return {"Ek": grad_part + noise_part, "grad_part": grad_part, "noise_part": noise_part}


def check_against_sampling(w, v, x, y, batch_size, n_probes, rng, loss="squared") -> Tuple[float, float]:
    """Sanity check: exact E[kappa] against a Monte-Carlo estimate. Returns (max |z|, max rel dev)."""
    from sgd_wti_realdata.benchmarks import batch_mean_grads
    ex = exact_kappa_moments(w, v, x, y, batch_size, loss)["Ek"]
    n = x.shape[0]
    acc = np.zeros_like(ex)
    acc2 = np.zeros_like(ex)
    for _ in range(n_probes):
        b = rng.integers(0, n, size=batch_size)
        gw, gv = batch_mean_grads(w, v, x[b], y[b], loss)
        kap = np.einsum("ij,ij->i", gw, gw) - np.einsum("ji,ji->i", gv, gv)
        acc += kap
        acc2 += kap * kap
    mc = acc / n_probes
    sem = np.sqrt(np.maximum(acc2 / n_probes - mc**2, 0.0) / n_probes)
    z = np.abs(mc - ex) / np.maximum(sem, 1e-300)
    rel = np.abs(mc - ex) / np.maximum(np.abs(ex), 1e-300)
    return float(np.max(z)), float(np.max(rel))
