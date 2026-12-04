from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from .dataset import load_dataset_cached


@dataclass
class RegimeDecision:
    regime: str
    regime_code: int
    periodicity_score: float
    amplitude_score: float
    zero_crossing_score: float
    trend_score: float
    edge_score: float


REGIME_CODE = {"convergent": 0, "oscillatory": 1, "divergent": 2}


class BNMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_width: int, num_classes: int, init_scale: float):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_width, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_width, affine=True)
        self.fc2 = nn.Linear(hidden_width, num_classes, bias=False)
        with torch.no_grad():
            self.fc1.weight.normal_(0.0, init_scale)
            self.fc2.weight.normal_(0.0, init_scale)
            self.bn1.weight.fill_(1.0)
            self.bn1.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.bn1(h)
        h = F.relu(h)
        return self.fc2(h)


def _iter_progress(iterable: Iterable, desc: str, enable: bool):
    return tqdm(iterable, desc=desc, leave=False) if enable else iterable


def _device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fft_peak_fraction(x: np.ndarray) -> float:
    if x.size < 4:
        return 0.0
    centered = x - x.mean()
    spec = np.abs(np.fft.rfft(centered))
    if spec.size <= 1:
        return 0.0
    body = spec[1:]
    denom = body.sum()
    if denom <= 0.0:
        return 0.0
    return float(body.max() / denom)


def _zero_crossing_fraction(x: np.ndarray) -> float:
    if x.size < 4:
        return 0.0
    centered = x - np.mean(x)
    signs = np.sign(centered)
    nonzero = signs != 0
    signs = signs[nonzero]
    if signs.size < 3:
        return 0.0
    return float(np.mean(signs[1:] * signs[:-1] < 0.0))


def _relative_amplitude(x: np.ndarray) -> float:
    return float(np.std(x) / (np.mean(np.abs(x)) + 1.0e-12))


def _tail_trend_score(x: np.ndarray) -> float:
    if x.size < 8:
        return 0.0
    half = x.size // 2
    return float(abs(np.mean(x[-half:]) - np.mean(x[:half])) / (np.mean(np.abs(x)) + 1.0e-12))


def classify_regime(
    val_loss_series: List[float],
    eff_lr_series: List[float],
    drift_series: List[float],
    norm_series: List[float],
    diverged: bool,
    periodicity_tail: int,
    amplitude_threshold: float,
    peak_threshold: float,
    zero_cross_threshold: float,
    trend_cap: float,
) -> RegimeDecision:
    if diverged:
        return RegimeDecision("divergent", REGIME_CODE["divergent"], 1.0, 1.0, 1.0, 1.0, 1.0)
    tail = min(periodicity_tail, len(eff_lr_series))
    if tail < 8:
        return RegimeDecision("convergent", REGIME_CODE["convergent"], 0.0, 0.0, 0.0, 0.0, 0.0)
    series = [
        np.asarray(eff_lr_series[-tail:], dtype=float),
        np.asarray(val_loss_series[-tail:], dtype=float),
        np.asarray(drift_series[-tail:], dtype=float),
        np.asarray(norm_series[-tail:], dtype=float),
    ]
    amplitude_score = max(_relative_amplitude(s) for s in series)
    periodicity_score = max(_fft_peak_fraction(s) for s in series)
    zero_crossing_score = max(_zero_crossing_fraction(s) for s in series)
    trend_score = min(_tail_trend_score(s) for s in series)
    edge_score = float(max(amplitude_score / max(amplitude_threshold, 1.0e-12), periodicity_score / max(peak_threshold, 1.0e-12), zero_crossing_score / max(zero_cross_threshold, 1.0e-12)))
    if amplitude_score >= amplitude_threshold and periodicity_score >= peak_threshold and zero_crossing_score >= zero_cross_threshold and trend_score <= trend_cap:
        return RegimeDecision("oscillatory", REGIME_CODE["oscillatory"], periodicity_score, amplitude_score, zero_crossing_score, trend_score, edge_score)
    return RegimeDecision("convergent", REGIME_CODE["convergent"], periodicity_score, amplitude_score, zero_crossing_score, trend_score, edge_score)


def evaluate(model: BNMLP, x: torch.Tensor, y: torch.Tensor) -> Tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        err = (logits.argmax(dim=1) != y).float().mean()
    return float(loss.item()), float(err.item())


def run_bn_regime(cfg: Dict, project_root: Path, show_progress: bool = True) -> Dict:
    torch.set_float32_matmul_precision("high")
    device = _device(str(cfg.get("device", "auto")))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    try:
        threads = int(cfg.get("torch_threads", 8))
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(max(1, min(threads, 4)))
    except Exception:
        pass
    steps = int(cfg["steps"])
    batch_size = int(cfg["batch_size"])
    ensemble = int(cfg["ensemble"])
    eval_interval = int(cfg["eval_interval"])
    div_loss = float(cfg["divergence_loss"])
    div_norm = float(cfg["divergence_norm"])
    amp_threshold = float(cfg["periodicity_amplitude_threshold"])
    peak_threshold = float(cfg["periodicity_peak_threshold"])
    zero_cross_threshold = float(cfg["periodicity_zero_cross_threshold"])
    trend_cap = float(cfg["periodicity_trend_cap"])
    periodicity_tail = int(cfg["periodicity_tail"])
    grad_clip = float(cfg["base_grad_clip"])
    scenarios = [(f"lr={float(lr):.3f}|wd={float(wd):.1e}", float(lr), float(wd)) for lr in cfg["lr_grid"] for wd in cfg["wd_grid"]]
    eval_steps = np.arange(0, steps + 1, eval_interval)
    eval_set = set(int(v) for v in eval_steps.tolist())
    if eval_steps[-1] != steps:
        eval_steps = np.append(eval_steps, steps)
        eval_set.add(steps)

    dataset_root = project_root.parents[1] / "data_cache" / "fashion_mnist"
    seed_rows, traj_rows = [], []
    for seed in _iter_progress(range(ensemble), "bn regime", show_progress):
        xtr, ytr, xva, yva = load_dataset_cached(dataset_root, str(cfg["dataset_name"]), int(cfg["train_subset"]), int(cfg["val_subset"]), 9000 + seed)
        xtr = xtr.to(device=device, dtype=torch.float32)
        ytr = ytr.to(device=device)
        xva = xva.to(device=device, dtype=torch.float32)
        yva = yva.to(device=device)
        n_tr, input_dim = xtr.shape
        num_classes = int(torch.max(ytr).item()) + 1
        rng = np.random.default_rng(8000 + seed)
        batches = rng.integers(0, n_tr, size=(steps, batch_size))
        for scenario, lr, wd in scenarios:
            torch.manual_seed(9000 + seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(9000 + seed)
            model = BNMLP(input_dim, int(cfg["hidden_width"]), num_classes, float(cfg["init_scale"])).to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd)
            val_loss_series, eff_lr_series, drift_series, norm_series = [], [], [], []
            max_norm = float((model.fc1.weight.detach() ** 2).sum().item())
            max_val_loss, clip_count = 0.0, 0.0
            diverged = False
            actual_steps = 0
            for step in range(steps):
                actual_steps += 1
                idx = torch.as_tensor(batches[step], device=device)
                xb, yb = xtr[idx], ytr[idx]
                optimizer.zero_grad(set_to_none=True)
                model.train()
                logits = model(xb)
                train_loss = F.cross_entropy(logits, yb)
                train_loss.backward()
                with torch.no_grad():
                    w1_before = model.fc1.weight.detach().clone()
                    w2_before = model.fc2.weight.detach().clone()
                    bn_gamma_before = model.bn1.weight.detach().clone()
                    g1 = model.fc1.weight.grad.detach().clone()
                    total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    clip_now = float(total_grad_norm > grad_clip)
                    optimizer.step()
                    w1_after = model.fc1.weight.detach().clone()
                    w2_after = model.fc2.weight.detach().clone()
                    bn_gamma_after = model.bn1.weight.detach().clone()
                    w1_norm_sq_before = float((w1_before * w1_before).sum().item())
                    w1_norm_sq_after = float((w1_after * w1_after).sum().item())
                    w2_norm_sq_after = float((w2_after * w2_after).sum().item())
                    gamma_norm_sq_after = float((bn_gamma_after * bn_gamma_after).sum().item())
                    delta_w1 = w1_after - w1_before
                    delta_w1_norm = float(torch.linalg.norm(delta_w1).item()) + 1.0e-12
                    radial_num = float((delta_w1 * w1_before).sum().item())
                    radial_den = float(torch.linalg.norm(w1_before).item()) + 1.0e-12
                    radial_step = radial_num / radial_den
                    radial_fraction = abs(radial_step) / delta_w1_norm
                    scale_drift_proxy = abs(np.log(w1_norm_sq_after + 1.0e-12) - np.log(w1_norm_sq_before + 1.0e-12)) / max(lr, 1.0e-12)
                    effective_lr_proxy = lr / max(w1_norm_sq_before, 1.0e-12)
                    grad_orthogonality = abs(float((g1 * w1_before).sum().item())) / ((float(torch.linalg.norm(g1).item()) + 1.0e-12) * (float(torch.linalg.norm(w1_before).item()) + 1.0e-12))
                    gamma_shift = float(torch.linalg.norm(bn_gamma_after - bn_gamma_before).item())
                clip_count += clip_now
                if (step + 1) in eval_set:
                    val_loss, val_err = evaluate(model, xva, yva)
                    max_val_loss = max(max_val_loss, val_loss)
                    val_loss_series.append(val_loss)
                    eff_lr_series.append(effective_lr_proxy)
                    drift_series.append(scale_drift_proxy)
                    norm_series.append(w1_norm_sq_after)
                    traj_rows.append({
                        "benchmark": "bn_regime",
                        "scenario": scenario,
                        "seed": seed,
                        "step": int(step + 1),
                        "train_loss": float(train_loss.item()),
                        "val_loss": float(val_loss),
                        "val_err": float(val_err),
                        "effective_lr_proxy": float(effective_lr_proxy),
                        "scale_drift_proxy": float(scale_drift_proxy),
                        "radial_fraction": float(radial_fraction),
                        "grad_orthogonality": float(grad_orthogonality),
                        "w1_norm_sq": float(w1_norm_sq_after),
                        "w2_norm_sq": float(w2_norm_sq_after),
                        "bn_gamma_norm_sq": float(gamma_norm_sq_after),
                        "bn_gamma_shift": float(gamma_shift),
                        "clip_activated": float(clip_now),
                    })
                    max_norm = max(max_norm, w1_norm_sq_after, w2_norm_sq_after, gamma_norm_sq_after)
                    if (not np.isfinite(val_loss)) or val_loss > div_loss or max_norm > div_norm:
                        diverged = True
                        break
            decision = classify_regime(
                val_loss_series,
                eff_lr_series,
                drift_series,
                norm_series,
                diverged,
                periodicity_tail,
                amp_threshold,
                peak_threshold,
                zero_cross_threshold,
                trend_cap,
            )
            final_val_loss, final_val_err = (float("nan"), float("nan")) if diverged else evaluate(model, xva, yva)
            tail = max(8, len(eff_lr_series) // 4) if eff_lr_series else 0
            seed_rows.append({
                "benchmark": "bn_regime",
                "scenario": scenario,
                "seed": seed,
                "lr": lr,
                "weight_decay": wd,
                "diverged": diverged,
                "regime": decision.regime,
                "regime_code": decision.regime_code,
                "periodicity_score": decision.periodicity_score,
                "amplitude_score": decision.amplitude_score,
                "zero_crossing_score": decision.zero_crossing_score,
                "trend_score": decision.trend_score,
                "edge_score": decision.edge_score,
                "final_val_loss": final_val_loss,
                "final_val_err": final_val_err,
                "tail_effective_lr_proxy": float(np.mean(eff_lr_series[-tail:])) if eff_lr_series else float("nan"),
                "tail_scale_drift_proxy": float(np.mean(drift_series[-tail:])) if drift_series else float("nan"),
                "tail_norm_sq": float(np.mean(norm_series[-tail:])) if norm_series else float("nan"),
                "clip_activation_rate": clip_count / max(1, actual_steps),
                "max_norm_sq": max_norm,
                "max_val_loss": max_val_loss,
            })
    return {"seed_df": pd.DataFrame(seed_rows), "traj_df": pd.DataFrame(traj_rows), "scenarios": [s[0] for s in scenarios], "eval_steps": eval_steps, "device": str(device)}
