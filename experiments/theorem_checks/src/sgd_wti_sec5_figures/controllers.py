import numpy as np


def clip_inf(x: np.ndarray, clip_value: float) -> np.ndarray:
    return np.clip(x, -clip_value, clip_value)


def rwbc_control(score_ema: np.ndarray, gram: np.ndarray, sigma2: float, alpha: float, eps: float, clip_value: float) -> np.ndarray:
    u = alpha * sigma2 * np.linalg.solve(gram + eps * np.eye(gram.shape[0]), score_ema)
    return clip_inf(u, clip_value)
