from __future__ import annotations

import numpy as np

METHOD_SGD = "sgd"
METHOD_RWBC = "rwbc"
METHOD_DWC_F = "dwc_f"
METHOD_DWC_F_IND = "dwc_f_ind"
METHOD_DWC_O = "dwc_o"
METHOD_DWC_A = "dwc_a"


def clip_scalar(u: float, clip: float) -> float:
    return float(np.clip(u, -clip, clip))


def rwbc_scalar_control(score_ema: float, orbit_norm_sq: float, sigma2: float, alpha: float, eps: float, control_clip: float) -> float:
    raw = alpha * sigma2 * score_ema / (orbit_norm_sq + eps)
    return clip_scalar(raw, control_clip)


def dwc_f_scalar_control(defect_rate_ema: float, orbit_norm_sq: float, alpha: float, eps: float, control_clip: float) -> float:
    raw = alpha * defect_rate_ema / (orbit_norm_sq + eps)
    return clip_scalar(raw, control_clip)


def dwc_o_scalar_control(observable_defect_rate_ema: float, observable_sensitivity: float, alpha: float, sensitivity_floor: float, control_clip: float) -> float:
    if abs(observable_sensitivity) <= sensitivity_floor:
        return 0.0
    raw = alpha * observable_defect_rate_ema / observable_sensitivity
    return clip_scalar(raw, control_clip)


def dwc_a_scalar_control(defect_rate: float, ema_abs_defect_rate: float, orbit_norm_sq: float, alpha: float, gain_cap: float, eps: float, control_clip: float) -> float:
    adaptive = min(gain_cap, abs(defect_rate) / (ema_abs_defect_rate + eps))
    raw = alpha * adaptive * defect_rate / (orbit_norm_sq + eps)
    return clip_scalar(raw, control_clip)
