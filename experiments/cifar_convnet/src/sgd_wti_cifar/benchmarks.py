"""Bias-free convolutional network on CIFAR-10 with exact interface rescaling
symmetries.

Model: f(x) = W3 . GAP(ReLU(conv2(ReLU(conv1(x))))), with bias-free
convolutions conv1: 3 -> c1 (5x5, stride 2, pad 2) and conv2: c1 -> c2
(3x3, stride 2, pad 1), global average pooling, and a bias-free linear read-out
W3.  Per-sample loss l = 0.5 ||f(x) - y||^2 against one-hot targets.

Positive homogeneity of the ReLU makes the per-sample loss exactly invariant
under the two interface rescalings

    (W1, W2) -> (e^rho W1, e^{-rho} W2)   and   (W2, W3) -> (e^rho W2, e^{-rho} W3),

so X1 = (W1, -W2, 0) and X2 = (0, W2, -W3) are per-sample parameter symmetries
with Noether potentials C1 = 0.5(||W1||^2 - ||W2||^2) and
C2 = 0.5(||W2||^2 - ||W3||^2).  The per-sample orthogonality
<g_{W1}(z), W1> = <g_{W2}(z), W2> = <g_{W3}(z), W3> (Euler identities along the
flows) holds for every input, so the one-step drift identity
Delta C_i / eta = (eta/2)(||g_up,B||^2 - ||g_down,B||^2) is exact per batch and
the conditional expectation adds the covariance-trace term with the population
1/n normalization.

All tensors are torch float64 on CPU: the drift identities are checked to
machine precision along the shipped trajectories, which float32 would not
support.  Per-sample gradient squared norms use the unfold representation of
the convolutions. Download the six CIFAR-10 batches via tools/download_cifar10.py.
"""
import gzip
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Match training-row order in the original archived experiment. This order
# determines which images a given seed selects.
TRAIN_BATCHES = ("data_batch_4", "data_batch_3", "data_batch_2", "data_batch_5", "data_batch_1")
DTYPE = torch.float64
DEVICE = torch.device("cpu")

# conv1: 3 -> c1, 5x5, stride 2, pad 2 (32x32 -> 16x16)
# conv2: c1 -> c2, 3x3, stride 2, pad 1 (16x16 -> 8x8)
K1, S1, P1 = 5, 2, 2
K2, S2, P2 = 3, 2, 1
OUT1, OUT2 = 16, 8


def _read_batch(cache_root: Path, name: str) -> Tuple[np.ndarray, np.ndarray]:
    path = cache_root / (name + ".gz")
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python tools/download_cifar10.py` first.")
    with gzip.open(path, "rb") as stream:
        batch = pickle.load(stream, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.float64) / 255.0
    return images, np.asarray(batch[b"labels"], dtype=np.int64)


def load_cifar10(cache_root: Path) -> Dict[str, np.ndarray]:
    """Read the training and test batches shipped in data_cache/cifar10."""
    batches = [_read_batch(cache_root, name) for name in TRAIN_BATCHES]
    images, labels = zip(*batches)
    x_test, y_test = _read_batch(cache_root, "test_batch")
    return {"x_train": np.concatenate(images), "y_train": np.concatenate(labels),
            "x_test": x_test, "y_test": y_test}


def subsample_split(raw: Dict[str, np.ndarray], seed: int, train_size: int, n_class: int):
    """Per-seed training subset (sampled without replacement) with per-channel
    centering computed on the subset and applied to the fixed test set."""
    rng = np.random.default_rng(seed)
    sel = rng.choice(raw["x_train"].shape[0], size=train_size, replace=False)
    x = raw["x_train"][sel]
    mean = x.mean(axis=(0, 2, 3), keepdims=True)
    x = x - mean
    y = np.eye(n_class)[raw["y_train"][sel]]
    x_test = raw["x_test"] - mean
    y_test = np.eye(n_class)[raw["y_test"]]
    to = lambda a: torch.as_tensor(a, dtype=DTYPE, device=DEVICE)
    return to(x), to(y), to(x_test), to(y_test)


def batch_indices(seed: int, steps: int, train_size: int, batch_size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, train_size, size=(steps, batch_size))


def initial_params(seed: int, c1: int, c2: int, n_class: int, scales) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(scale=scales[0], size=(c1, 3, K1, K1))
    w2 = rng.normal(scale=scales[1], size=(c2, c1, K2, K2))
    w3 = rng.normal(scale=scales[2], size=(n_class, c2))
    to = lambda a: torch.as_tensor(a, dtype=DTYPE, device=DEVICE)
    return to(w1), to(w2), to(w3)


def forward(w1, w2, w3, x):
    """Forward pass keeping the intermediates needed by the manual backward."""
    pre1 = F.conv2d(x, w1, stride=S1, padding=P1)
    act1 = F.relu(pre1)
    pre2 = F.conv2d(act1, w2, stride=S2, padding=P2)
    act2 = F.relu(pre2)
    gap = act2.mean(dim=(2, 3))
    f = gap @ w3.T
    return pre1, act1, pre2, act2, gap, f


def _backward_deltas(w2, w3, pre1, pre2, e):
    """Pre-activation sensitivities delta_l = dl/dpre_l for the squared loss,
    per sample (n, c, H, W)."""
    n_pos2 = pre2.shape[2] * pre2.shape[3]
    d_gap = e @ w3                                        # (n, c2)
    d_pre2 = (d_gap / n_pos2)[:, :, None, None] * (pre2 > 0)
    d_act1 = F.conv_transpose2d(d_pre2, w2, stride=S2, padding=P2,
                                output_padding=S2 - 1)
    d_pre1 = d_act1 * (pre1 > 0)
    return d_pre1, d_pre2


def _conv_grads(x, act1, gap, d_pre1, d_pre2, e, n):
    """Batch-mean gradients of the three weight blocks via unfold."""
    p1 = F.unfold(x, K1, stride=S1, padding=P1)           # (n, 3*K1*K1, P)
    u1 = d_pre1.flatten(2)                                # (n, c1, P)
    g1 = torch.einsum("nop,nkp->ok", u1, p1) / n
    p2 = F.unfold(act1, K2, stride=S2, padding=P2)
    u2 = d_pre2.flatten(2)
    g2 = torch.einsum("nop,nkp->ok", u2, p2) / n
    g3 = e.T @ gap / n
    return g1.reshape(-1, 3, K1, K1), g2.reshape(-1, act1.shape[1], K2, K2), g3


def batch_mean_grads(w1, w2, w3, xb, yb):
    pre1, act1, pre2, act2, gap, f = forward(w1, w2, w3, xb)
    e = f - yb
    d_pre1, d_pre2 = _backward_deltas(w2, w3, pre1, pre2, e)
    return _conv_grads(xb, act1, gap, d_pre1, d_pre2, e, xb.shape[0])


def _per_sample_sq_norms(x, act1, gap, d_pre1, d_pre2, e):
    """Per-sample squared Frobenius norms of the three weight-block gradients."""
    p1 = F.unfold(x, K1, stride=S1, padding=P1)
    u1 = d_pre1.flatten(2)
    g1n = torch.einsum("nop,nkp->nok", u1, p1)
    sq1 = torch.einsum("nok,nok->n", g1n, g1n)
    p2 = F.unfold(act1, K2, stride=S2, padding=P2)
    u2 = d_pre2.flatten(2)
    g2n = torch.einsum("nop,nkp->nok", u2, p2)
    sq2 = torch.einsum("nok,nok->n", g2n, g2n)
    sq3 = (e * e).sum(dim=1) * (gap * gap).sum(dim=1)
    return sq1, sq2, sq3


def loss_value(f, y):
    return 0.5 * float(((f - y) ** 2).sum(dim=1).mean())


def noether(w_up, w_down) -> float:
    return 0.5 * (float((w_up * w_up).sum()) - float((w_down * w_down).sum()))


def full_dataset_stats(w1, w2, w3, x, y, lr: float, batch_size: int, chunk: int = 1024) -> Dict[str, float]:
    """Exact conditional drift prediction for both interface channels at the
    visited state, accumulated in chunks over the training set."""
    n = x.shape[0]
    g1 = torch.zeros_like(w1)
    g2 = torch.zeros_like(w2)
    g3 = torch.zeros_like(w3)
    s1 = s2 = s3 = 0.0
    total_loss = 0.0
    for lo in range(0, n, chunk):
        xb, yb = x[lo:lo + chunk], y[lo:lo + chunk]
        m = xb.shape[0]
        pre1, act1, pre2, act2, gap, f = forward(w1, w2, w3, xb)
        e = f - yb
        d_pre1, d_pre2 = _backward_deltas(w2, w3, pre1, pre2, e)
        c1g, c2g, c3g = _conv_grads(xb, act1, gap, d_pre1, d_pre2, e, m)
        g1 += c1g * (m / n)
        g2 += c2g * (m / n)
        g3 += c3g * (m / n)
        q1, q2, q3 = _per_sample_sq_norms(xb, act1, gap, d_pre1, d_pre2, e)
        s1 += float(q1.sum())
        s2 += float(q2.sum())
        s3 += float(q3.sum())
        total_loss += 0.5 * float(((f - yb) ** 2).sum())
    full1, full2, full3 = float((g1 * g1).sum()), float((g2 * g2).sum()), float((g3 * g3).sum())
    tr1, tr2, tr3 = s1 / n - full1, s2 / n - full2, s3 / n - full3
    out = {"loss": total_loss / n}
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


def batch_grads_and_score(w1, w2, w3, xb, yb):
    """Batch-mean gradients plus the ddof=1 sample-covariance noise score
    tr(Sigma_hat_W1) - tr(Sigma_hat_W2) for the conv-interface channel."""
    n = xb.shape[0]
    pre1, act1, pre2, act2, gap, f = forward(w1, w2, w3, xb)
    e = f - yb
    d_pre1, d_pre2 = _backward_deltas(w2, w3, pre1, pre2, e)
    g1, g2, g3 = _conv_grads(xb, act1, gap, d_pre1, d_pre2, e, n)
    q1, q2, _ = _per_sample_sq_norms(xb, act1, gap, d_pre1, d_pre2, e)
    if n > 1:
        tr1 = (float(q1.sum()) - n * float((g1 * g1).sum())) / (n - 1)
        tr2 = (float(q2.sum()) - n * float((g2 * g2).sum())) / (n - 1)
    else:
        tr1 = tr2 = 0.0
    return g1, g2, g3, tr1 - tr2


def eval_metrics(w1, w2, w3, x, y, chunk: int = 2048) -> Tuple[float, float]:
    n = x.shape[0]
    total_loss, correct = 0.0, 0
    for lo in range(0, n, chunk):
        xb, yb = x[lo:lo + chunk], y[lo:lo + chunk]
        _, _, _, _, _, f = forward(w1, w2, w3, xb)
        total_loss += 0.5 * float(((f - yb) ** 2).sum())
        correct += int((f.argmax(dim=1) == yb.argmax(dim=1)).sum())
    return total_loss / n, correct / n
