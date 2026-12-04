"""Two-layer multi-output ReLU network on Fashion-MNIST with exact per-neuron
rescaling symmetry.

Model: f(x) = V ReLU(W x), W in R^{m x d}, V in R^{c x m}, per-sample loss
l = 0.5 ||f(x) - y||^2 against one-hot targets.  Positive homogeneity of the
ReLU makes the per-sample loss exactly invariant under
(W, V) -> (e^rho W, e^{-rho} V), so X = (W, -V) is a per-sample parameter
symmetry with Noether potential C = 0.5 (||W||_F^2 - ||V||_F^2).  The
per-sample orthogonality <g_W, W> - <g_V, V> = 0 holds pointwise for every
input (pre * 1[pre>0] = act identically), so the one-step drift identity
Delta C / eta = (eta/2)(||g_W,B||_F^2 - ||g_V,B||_F^2) is exact per batch on
the real data distribution, with no teacher structure assumed.
"""
import gzip
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

def load_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[:4], "big")
    if magic == 2051:
        n = int.from_bytes(data[4:8], "big")
        rows = int.from_bytes(data[8:12], "big")
        cols = int.from_bytes(data[12:16], "big")
        return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, rows * cols)
    if magic == 2049:
        return np.frombuffer(data, dtype=np.uint8, offset=8)
    raise ValueError(f"Unrecognized IDX magic {magic} in {path}")


def load_fashion_mnist(cache_root: Path) -> Dict[str, np.ndarray]:
    x_train = load_idx(cache_root / "train-images-idx3-ubyte.gz").astype(np.float64) / 255.0
    y_train = load_idx(cache_root / "train-labels-idx1-ubyte.gz").astype(np.int64)
    x_test = load_idx(cache_root / "t10k-images-idx3-ubyte.gz").astype(np.float64) / 255.0
    y_test = load_idx(cache_root / "t10k-labels-idx1-ubyte.gz").astype(np.int64)
    return {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}


def subsample_split(raw: Dict[str, np.ndarray], seed: int, train_size: int, n_class: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-seed training subset (sampled without replacement) with centered pixels.

    The centering statistics are computed on the selected training subset and
    applied to the fixed test set, so each seed sees a self-contained task.
    """
    rng = np.random.default_rng(seed)
    sel = rng.choice(raw["x_train"].shape[0], size=train_size, replace=False)
    x = raw["x_train"][sel]
    mean = x.mean(axis=0, keepdims=True)
    x = x - mean
    y = np.eye(n_class)[raw["y_train"][sel]]
    x_test = raw["x_test"] - mean
    y_test = np.eye(n_class)[raw["y_test"]]
    return x, y, x_test, y_test


def batch_indices(seed: int, steps: int, train_size: int, batch_size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, train_size, size=(steps, batch_size))


def batch_indices_epoch_shuffle(seed: int, steps: int, train_size: int, batch_size: int) -> np.ndarray:
    """Without-replacement epoch-shuffled batches: each epoch permutes the
    training indices and slices them into consecutive batches of batch_size,
    re-permuting once an epoch is exhausted, until `steps` batches are filled.
    Any remainder samples that do not fill a full batch at the end of an
    epoch are dropped (train_size is a multiple of batch_size for the
    configurations this is used with, so no samples are ever dropped)."""
    rng = np.random.default_rng(seed)
    n_batches_per_epoch = train_size // batch_size
    batches = np.empty((steps, batch_size), dtype=np.int64)
    filled = 0
    while filled < steps:
        perm = rng.permutation(train_size)
        usable = perm[: n_batches_per_epoch * batch_size].reshape(n_batches_per_epoch, batch_size)
        take = min(n_batches_per_epoch, steps - filled)
        batches[filled:filled + take] = usable[:take]
        filled += take
    return batches


def initial_params(seed: int, hidden: int, dim: int, n_class: int, init_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.normal(scale=init_scale, size=(hidden, dim))
    v = rng.normal(scale=init_scale, size=(n_class, hidden))
    return w, v


def forward(w: np.ndarray, v: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre = x @ w.T
    act = np.maximum(pre, 0.0)
    return pre, act, act @ v.T


def error_signal(f: np.ndarray, y: np.ndarray, loss: str) -> np.ndarray:
    """Per-sample gradient of the loss at the logits.

    squared:        l = 0.5||f - y||^2          -> e = f - y
    cross_entropy:  l = -log softmax(f)[label]  -> e = softmax(f) - y
    Both losses act through f alone, so the per-neuron rescaling symmetry and
    the per-sample orthogonality <g_W, W> - <g_V, V> = e . f - e . f = 0 hold
    verbatim; only the error signal changes.
    """
    if loss == "squared":
        return f - y
    if loss == "cross_entropy":
        z = f - f.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        return p - y
    raise ValueError(f"Unknown loss: {loss}")


def loss_value(f: np.ndarray, y: np.ndarray, loss: str) -> float:
    if loss == "squared":
        e = f - y
        return 0.5 * float(np.mean(np.sum(e * e, axis=1)))
    z = f - f.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -float(np.mean(np.sum(y * logp, axis=1)))


def batch_mean_grads(w: np.ndarray, v: np.ndarray, xb: np.ndarray, yb: np.ndarray, loss: str = "squared") -> Tuple[np.ndarray, np.ndarray]:
    pre, act, f = forward(w, v, xb)
    e = error_signal(f, yb, loss)
    n = xb.shape[0]
    g_v = e.T @ act / n
    coef = (e @ v) * (pre > 0.0)
    g_w = coef.T @ xb / n
    return g_w, g_v


def batch_grads_and_score(w: np.ndarray, v: np.ndarray, xb: np.ndarray, yb: np.ndarray, loss: str = "squared") -> Tuple[np.ndarray, np.ndarray, float]:
    """Batch-mean gradients plus the ddof=1 sample-covariance noise score
    tr(Sigma_hat_W) - tr(Sigma_hat_V), using the rank-one per-sample structure
    ||g_W(z)||_F^2 = ||coef_z||^2 ||x_z||^2 and ||g_V(z)||_F^2 = ||e_z||^2 ||act_z||^2."""
    pre, act, f = forward(w, v, xb)
    e = error_signal(f, yb, loss)
    n = xb.shape[0]
    g_v = e.T @ act / n
    coef = (e @ v) * (pre > 0.0)
    g_w = coef.T @ xb / n
    per_gw_sq = np.einsum("ij,ij->i", coef, coef) * np.einsum("ij,ij->i", xb, xb)
    per_gv_sq = np.einsum("ij,ij->i", e, e) * np.einsum("ij,ij->i", act, act)
    if n > 1:
        tr_w = (float(per_gw_sq.sum()) - n * float(np.sum(g_w * g_w))) / (n - 1)
        tr_v = (float(per_gv_sq.sum()) - n * float(np.sum(g_v * g_v))) / (n - 1)
    else:
        tr_w = tr_v = 0.0
    return g_w, g_v, tr_w - tr_v


def noether_potential(w: np.ndarray, v: np.ndarray) -> float:
    return 0.5 * (float(np.sum(w * w)) - float(np.sum(v * v)))


def orbit_norm_sq(w: np.ndarray, v: np.ndarray) -> float:
    return float(np.sum(w * w)) + float(np.sum(v * v))


def full_dataset_stats(w: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray, lr: float, batch_size: int, loss: str = "squared") -> Dict[str, float]:
    """Exact conditional drift prediction at the visited state:

    E[Delta C | theta]/eta = (eta/2)(||grad_W L||_F^2 - ||grad_V L||_F^2)
                           + (eta/2S)(tr Sigma_WW - tr Sigma_VV),

    with the population 1/n covariance normalization (mini-batches are sampled
    with replacement from the empirical data law).
    """
    pre, act, f = forward(w, v, x)
    e = error_signal(f, y, loss)
    n = x.shape[0]
    g_v = e.T @ act / n
    coef = (e @ v) * (pre > 0.0)
    g_w = coef.T @ x / n
    per_gw_sq = np.einsum("ij,ij->i", coef, coef) * np.einsum("ij,ij->i", x, x)
    per_gv_sq = np.einsum("ij,ij->i", e, e) * np.einsum("ij,ij->i", act, act)
    tr_sigma_w = float(per_gw_sq.mean()) - float(np.sum(g_w * g_w))
    tr_sigma_v = float(per_gv_sq.mean()) - float(np.sum(g_v * g_v))
    score = tr_sigma_w - tr_sigma_v
    grad_sq_correction = 0.5 * lr * (float(np.sum(g_w * g_w)) - float(np.sum(g_v * g_v)))
    noise_term = lr / (2.0 * batch_size) * score
    return {
        "score": score,
        "grad_sq_correction": grad_sq_correction,
        "noise_term": noise_term,
        "predicted_drift": grad_sq_correction + noise_term,
        "loss": loss_value(f, y, loss),
    }


def eval_metrics(w: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray, loss: str = "squared") -> Tuple[float, float]:
    """Full-set loss and top-1 accuracy."""
    _, _, f = forward(w, v, x)
    acc = float(np.mean(np.argmax(f, axis=1) == np.argmax(y, axis=1)))
    return loss_value(f, y, loss), acc


# ---------------------------------------------------------------------------
# Three-layer variant: f(x) = W3 ReLU(W2 ReLU(W1 x)).  Per-neuron rescaling
# between consecutive layers is exact; the aggregate per-layer generators give
# two Noether channels C1 = 0.5(||W1||^2 - ||W2||^2), C2 = 0.5(||W2||^2 - ||W3||^2).
# Per-sample gradients stay rank-one per layer (g_Wl(z) = delta_l(z) a_{l-1}(z)^T),
# so per-sample squared norms are computable from one batched forward/backward.
# ---------------------------------------------------------------------------

def initial_params3(seed: int, h1: int, h2: int, dim: int, n_class: int, scales) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(scale=scales[0], size=(h1, dim))
    w2 = rng.normal(scale=scales[1], size=(h2, h1))
    w3 = rng.normal(scale=scales[2], size=(n_class, h2))
    return w1, w2, w3


def _forward_backward3(w1, w2, w3, x, y, loss: str):
    a1 = np.maximum(x @ w1.T, 0.0)
    a2 = np.maximum(a1 @ w2.T, 0.0)
    f = a2 @ w3.T
    d3 = error_signal(f, y, loss)
    d2 = (d3 @ w3) * (a2 > 0.0)
    d1 = (d2 @ w2) * (a1 > 0.0)
    return a1, a2, f, d1, d2, d3


def batch_mean_grads3(w1, w2, w3, xb, yb, loss: str = "squared"):
    a1, a2, f, d1, d2, d3 = _forward_backward3(w1, w2, w3, xb, yb, loss)
    n = xb.shape[0]
    return d1.T @ xb / n, d2.T @ a1 / n, d3.T @ a2 / n


def noether3(w_up: np.ndarray, w_down: np.ndarray) -> float:
    return 0.5 * (float(np.sum(w_up * w_up)) - float(np.sum(w_down * w_down)))


def full_dataset_stats3(w1, w2, w3, x, y, lr: float, batch_size: int, loss: str = "squared") -> Dict[str, float]:
    """Exact conditional drift prediction for both per-layer channels."""
    a1, a2, f, d1, d2, d3 = _forward_backward3(w1, w2, w3, x, y, loss)
    n = x.shape[0]
    g1 = d1.T @ x / n
    g2 = d2.T @ a1 / n
    g3 = d3.T @ a2 / n
    sq = lambda d, a: np.einsum("ij,ij->i", d, d) * np.einsum("ij,ij->i", a, a)
    per1, per2, per3 = sq(d1, x), sq(d2, a1), sq(d3, a2)
    full1, full2, full3 = float(np.sum(g1 * g1)), float(np.sum(g2 * g2)), float(np.sum(g3 * g3))
    tr1, tr2, tr3 = float(per1.mean()) - full1, float(per2.mean()) - full2, float(per3.mean()) - full3
    out = {"loss": loss_value(f, y, loss)}
    for name, (fu, fd, tu, td) in {
        "c1": (full1, full2, tr1, tr2),
        "c2": (full2, full3, tr2, tr3),
    }.items():
        grad_sq = 0.5 * lr * (fu - fd)
        noise = lr / (2.0 * batch_size) * (tu - td)
        out[f"{name}_grad_sq"] = grad_sq
        out[f"{name}_noise"] = noise
        out[f"{name}_pred"] = grad_sq + noise
    return out
