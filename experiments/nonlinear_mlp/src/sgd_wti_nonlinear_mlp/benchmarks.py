"""Two-layer ReLU network with exact per-neuron rescaling symmetry.

Model: f(x) = v^T ReLU(W x), W in R^{m x d}, v in R^m.  ReLU positive
homogeneity makes the per-sample loss exactly invariant under
(W, v) -> (e^rho W, e^{-rho} v), so X = (W, -v) is a per-sample parameter
symmetry in the sense of the manuscript, with Noether potential
C = 0.5 (||W||_F^2 - ||v||^2).  The per-sample orthogonality
<g_W, W> - <g_v, v> = 0 holds pointwise (pre * 1[pre>0] = act regardless of
the subgradient convention at the kink), so the one-step drift identity
Delta C / eta = (eta/2)(||g_W,B||^2 - ||g_v,B||^2) is exact per batch.
"""
from typing import Dict, Tuple

import numpy as np


def teacher_dataset(seed: int, train_size: int, dim: int, teacher_hidden: int, target_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(train_size, dim))
    wt = rng.normal(scale=1.0 / np.sqrt(dim), size=(teacher_hidden, dim))
    vt = rng.normal(size=teacher_hidden)
    y = np.maximum(x @ wt.T, 0.0) @ vt
    y = target_scale * y / max(float(np.std(y)), 1.0e-12)
    return x, y


def batch_indices(seed: int, steps: int, train_size: int, batch_size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, train_size, size=(steps, batch_size))


def initial_params(seed: int, hidden: int, dim: int, init_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.normal(scale=init_scale, size=(hidden, dim))
    v = rng.normal(scale=init_scale, size=hidden)
    return w, v


def forward(w: np.ndarray, v: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre = x @ w.T
    act = np.maximum(pre, 0.0)
    f = act @ v
    return pre, act, f


def batch_mean_grads(w: np.ndarray, v: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pre, act, f = forward(w, v, xb)
    e = f - yb
    g_v = (e[:, None] * act).mean(axis=0)
    coef = e[:, None] * (pre > 0.0) * v[None, :]
    g_w = coef.T @ xb / xb.shape[0]
    return g_w, g_v


def batch_grads_and_score(w: np.ndarray, v: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Batch-mean gradients plus the ddof=1 sample-covariance noise score
    tr(Sigma_hat_W) - tr(Sigma_hat_v), mirroring the rWBC score of the
    diagonal benchmark."""
    pre, act, f = forward(w, v, xb)
    e = f - yb
    n = xb.shape[0]
    per_gv = e[:, None] * act                                # (S, m)
    coef = e[:, None] * (pre > 0.0) * v[None, :]             # (S, m)
    g_v = per_gv.mean(axis=0)
    g_w = coef.T @ xb / n
    # ||g_W(z)||_F^2 = e^2 * sum_i (v_i m_i)^2 * ||x||^2 (rank-one structure)
    per_gw_sq = np.sum(coef * coef, axis=1) * np.sum(xb * xb, axis=1)
    per_gv_sq = np.sum(per_gv * per_gv, axis=1)
    if n > 1:
        tr_w = (float(per_gw_sq.sum()) - n * float(np.sum(g_w * g_w))) / (n - 1)
        tr_v = (float(per_gv_sq.sum()) - n * float(np.dot(g_v, g_v))) / (n - 1)
    else:
        tr_w = tr_v = 0.0
    return g_w, g_v, tr_w - tr_v


def noether_potential(w: np.ndarray, v: np.ndarray) -> float:
    return 0.5 * (float(np.sum(w * w)) - float(np.dot(v, v)))


def orbit_norm_sq(w: np.ndarray, v: np.ndarray) -> float:
    return float(np.sum(w * w)) + float(np.dot(v, v))


def apply_exact_rescaling(w: np.ndarray, v: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    fac = np.exp(rho)
    return fac * w, v / fac


def full_dataset_stats(w: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray, lr: float, batch_size: int) -> Dict[str, float]:
    """Exact conditional drift prediction at the visited state.

    E[Delta C | theta]/eta = (eta/2)(||grad_W L||^2 - ||grad_v L||^2)
                           + (eta/2S)(tr Sigma_WW - tr Sigma_vv),
    with the population 1/n covariance normalization (sampling with
    replacement from the empirical data law).
    """
    pre, act, f = forward(w, v, x)
    e = f - y
    n = x.shape[0]
    per_gv = e[:, None] * act
    coef = e[:, None] * (pre > 0.0) * v[None, :]
    g_v = per_gv.mean(axis=0)
    g_w = coef.T @ x / n
    per_gw_sq = np.sum(coef * coef, axis=1) * np.sum(x * x, axis=1)
    per_gv_sq = np.sum(per_gv * per_gv, axis=1)
    tr_sigma_w = float(per_gw_sq.mean()) - float(np.sum(g_w * g_w))
    tr_sigma_v = float(per_gv_sq.mean()) - float(np.dot(g_v, g_v))
    score = tr_sigma_w - tr_sigma_v
    grad_sq_correction = 0.5 * lr * (float(np.sum(g_w * g_w)) - float(np.dot(g_v, g_v)))
    noise_term = lr / (2.0 * batch_size) * score
    return {
        "score": score,
        "grad_sq_correction": grad_sq_correction,
        "noise_term": noise_term,
        "predicted_drift": grad_sq_correction + noise_term,
        "loss": 0.5 * float(np.mean(e * e)),
    }
