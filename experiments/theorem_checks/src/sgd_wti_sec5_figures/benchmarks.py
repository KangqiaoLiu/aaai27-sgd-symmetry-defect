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



def per_sample_two_block_gradients(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pred = x @ (a * b)
    err = pred - y
    g_a = err[:, None] * (x * b[None, :])
    g_b = err[:, None] * (x * a[None, :])
    return g_a, g_b



def minibatch_two_block_gradients(a: np.ndarray, b: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g_a, g_b = per_sample_two_block_gradients(a, b, xb, yb)
    return g_a, g_b, g_a.mean(axis=0), g_b.mean(axis=0)



def noether_potential(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * (np.dot(a, a) - np.dot(b, b))



def orbit_norm(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, a) + np.dot(b, b)



def apply_exact_rescaling(a: np.ndarray, b: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    fac = np.exp(rho)
    return fac * a, b / fac



def jacobian_vector_product(
    a: np.ndarray,
    b: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    v_a: np.ndarray,
    v_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact directional derivative of the batch-mean gradient along (v_a, v_b).

    Returns (d gbar_a / d theta) v and (d gbar_b / d theta) v in closed form for
    the diagonal two-block model; no finite differences involved.
    """
    pred = xb @ (a * b)
    err = pred - yb
    derr = xb @ (v_a * b + a * v_b)
    dga = (derr[:, None] * (xb * b[None, :]) + err[:, None] * (xb * v_b[None, :])).mean(axis=0)
    dgb = (derr[:, None] * (xb * a[None, :]) + err[:, None] * (xb * v_a[None, :])).mean(axis=0)
    return dga, dgb



def sgd_map_jvp(
    a: np.ndarray,
    b: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    lr: float,
    v_a: np.ndarray,
    v_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact DF_B(theta) (v_a, v_b) for F_B(theta) = theta - lr * gbar_B(theta)."""
    dga, dgb = jacobian_vector_product(a, b, xb, yb, v_a, v_b)
    return v_a - lr * dga, v_b - lr * dgb



def one_step_defect(
    a: np.ndarray,
    b: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    lr: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact one-step symmetry defect D = X(F_B(theta)) - DF_B(theta) X(theta).

    Returns (d_a, d_b, a1, b1) where (a1, b1) = F_B(theta) and (d_a, d_b) are the
    two blocks of D, computed with the analytic Jacobian-vector product.
    """
    _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
    a1 = a - lr * ga_bar
    b1 = b - lr * gb_bar
    dfx_a, dfx_b = sgd_map_jvp(a, b, xb, yb, lr, a, -b)
    return a1 - dfx_a, (-b1) - dfx_b, a1, b1



def bracket_X_g(
    a: np.ndarray,
    b: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact commutator [X, gbar_B] = (grad gbar_B) X - (grad X) gbar_B for X = (a, -b)."""
    _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
    dga, dgb = jacobian_vector_product(a, b, xb, yb, a, -b)
    return dga - ga_bar, dgb + gb_bar



def nonlinear_generator(a: np.ndarray, b: np.ndarray, beta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Nonlinear per-sample symmetry generator X_beta = (w*a, -w*b), w_i = 1 + beta (a_i^2 - b_i^2)/2.

    Tangency b*X_a + a*X_b = 0 holds per coordinate, so the flow of X_beta
    preserves u = a*b pointwise and hence the per-sample loss exactly.  For
    beta = 0 this reduces to the linear rescaling generator; for beta != 0 the
    generator has nonvanishing second derivative, so the one-step defect
    acquires a genuine Taylor remainder.
    """
    w = 1.0 + 0.5 * beta * (a * a - b * b)
    return w * a, -(w * b)



def nonlinear_generator_jacobian_action(
    a: np.ndarray,
    b: np.ndarray,
    beta: float,
    v_a: np.ndarray,
    v_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact (grad X_beta) v for the nonlinear generator; per-coordinate 2x2 blocks."""
    da_a = 1.0 + 0.5 * beta * (3.0 * a * a - b * b)
    da_b = -beta * a * b
    db_a = -beta * a * b
    db_b = -1.0 - 0.5 * beta * (a * a - 3.0 * b * b)
    return da_a * v_a + da_b * v_b, db_a * v_a + db_b * v_b



def nonlinear_generator_hessian_quadratic(
    a: np.ndarray,
    b: np.ndarray,
    beta: float,
    v_a: np.ndarray,
    v_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact directional second derivative (grad^2 X_beta)[v, v], closed form."""
    h_a = 3.0 * beta * a * v_a * v_a - 2.0 * beta * b * v_a * v_b - beta * a * v_b * v_b
    h_b = -beta * b * v_a * v_a - 2.0 * beta * a * v_a * v_b + 3.0 * beta * b * v_b * v_b
    return h_a, h_b



def one_step_defect_general(
    a: np.ndarray,
    b: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    lr: float,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact defect D = X_beta(F_B theta) - DF_B(theta) X_beta(theta) for the nonlinear generator."""
    _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
    a1 = a - lr * ga_bar
    b1 = b - lr * gb_bar
    xa, xb_gen = nonlinear_generator(a, b, beta)
    dfx_a, dfx_b = sgd_map_jvp(a, b, xb, yb, lr, xa, xb_gen)
    x1_a, x1_b = nonlinear_generator(a1, b1, beta)
    return x1_a - dfx_a, x1_b - dfx_b, a1, b1



def bracket_X_g_general(
    a: np.ndarray,
    b: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact [X_beta, gbar_B] = (grad gbar_B) X_beta - (grad X_beta) gbar_B."""
    _, _, ga_bar, gb_bar = minibatch_two_block_gradients(a, b, xb, yb)
    xa, xb_gen = nonlinear_generator(a, b, beta)
    dga, dgb = jacobian_vector_product(a, b, xb, yb, xa, xb_gen)
    nxa, nxb = nonlinear_generator_jacobian_action(a, b, beta, ga_bar, gb_bar)
    return dga - nxa, dgb - nxb



def empirical_two_block_stats(
    a: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    lr: float,
    batch_size: int,
) -> Dict[str, float]:
    g_a, g_b = per_sample_two_block_gradients(a, b, x, y)
    g_a_mean = g_a.mean(axis=0)
    g_b_mean = g_b.mean(axis=0)
    c_a = g_a - g_a_mean
    c_b = g_b - g_b_mean
    # Population (1/n) normalization: batches are sampled i.i.d. with replacement
    # from the empirical data law, so Var(batch mean) = Sigma_pop / S exactly.
    denom = max(x.shape[0], 1)
    trace_sigma_aa = float(np.sum(c_a * c_a) / denom)
    trace_sigma_bb = float(np.sum(c_b * c_b) / denom)
    score = trace_sigma_aa - trace_sigma_bb
    sigma2 = sigma2_from_lr_batch(lr, batch_size)
    grad_sq_correction = 0.5 * lr * (float(np.dot(g_a_mean, g_a_mean)) - float(np.dot(g_b_mean, g_b_mean)))
    noise_term = sigma2 * score
    loss = 0.5 * float(np.mean((x @ (a * b) - y) ** 2))
    return {
        "trace_sigma_aa": trace_sigma_aa,
        "trace_sigma_bb": trace_sigma_bb,
        "score": score,
        "grad_sq_correction": grad_sq_correction,
        "noise_term": noise_term,
        "predicted_drift": grad_sq_correction + noise_term,
        "loss": loss,
    }
