from typing import Dict, Tuple

import numpy as np


def fixed_dataset(seed: int, train_size: int, dim: int, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(train_size, dim))
    y = x @ target
    return x, y


def batch_indices(seed: int, steps: int, train_size: int, batch_size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, train_size, size=(steps, batch_size))


def sigma2_from_lr_batch(lr: float, batch_size: int) -> float:
    return lr / (2.0 * batch_size)


def single_target(dim: int, scale: float) -> np.ndarray:
    i = np.arange(dim)
    v = np.cos(0.35 * i) + 0.25 * np.sin(0.11 * i)
    v = v / np.linalg.norm(v)
    return scale * v


def initial_two_block(seed: int, dim: int, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=scale, size=dim)
    b = rng.normal(scale=scale, size=dim)
    return a, b


def apply_exact_rescaling(a: np.ndarray, b: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    fac = np.exp(rho)
    return fac * a, b / fac


def per_sample_two_block_gradients(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pred = x @ (a * b)
    err = pred - y
    g_a = err[:, None] * (x * b[None, :])
    g_b = err[:, None] * (x * a[None, :])
    return g_a, g_b


def minibatch_two_block_gradients(a: np.ndarray, b: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g_a, g_b = per_sample_two_block_gradients(a, b, xb, yb)
    return g_a, g_b, g_a.mean(axis=0), g_b.mean(axis=0)


def minibatch_score_from_grads(g_a: np.ndarray, g_b: np.ndarray, population: bool = False) -> Dict[str, float]:
    g_a_mean = g_a.mean(axis=0)
    g_b_mean = g_b.mean(axis=0)
    c_a = g_a - g_a_mean
    c_b = g_b - g_b_mean
    # ddof=1 gives the unbiased estimate of the population covariance from an
    # i.i.d. minibatch (controller path); population=True uses the exact 1/n
    # normalization when the full dataset itself is the population.
    denom = max(g_a.shape[0], 1) if population else max(g_a.shape[0] - 1, 1)
    trace_sigma_aa = float(np.sum(c_a * c_a) / denom)
    trace_sigma_bb = float(np.sum(c_b * c_b) / denom)
    return {
        "trace_sigma_aa": trace_sigma_aa,
        "trace_sigma_bb": trace_sigma_bb,
        "score": trace_sigma_aa - trace_sigma_bb,
    }


def noether_potential(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * (np.dot(a, a) - np.dot(b, b))


def orbit_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, a) + np.dot(b, b))


def ordinary_observable(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * orbit_norm(a, b)


def observable_sensitivity(a: np.ndarray, b: np.ndarray) -> float:
    return float(2.0 * noether_potential(a, b))


def full_loss(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    pred = x @ (a * b)
    return 0.5 * float(np.mean((pred - y) ** 2))


def full_dataset_score(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    g_a, g_b = per_sample_two_block_gradients(a, b, x, y)
    return float(minibatch_score_from_grads(g_a, g_b, population=True)["score"])
