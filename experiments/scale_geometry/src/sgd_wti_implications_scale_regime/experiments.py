from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from . import VERSION
from .exact_geometry_benchmark import run_exact_geometry
from .io_utils import save_dataframe, save_json, save_npz


EXACT_SUMMARY_COLS = [
    "mean_abs_defect_rate",
    "tail_abs_defect_rate",
    "mean_abs_stoch_defect_rate",
    "tail_abs_stoch_defect_rate",
    "mean_abs_explicit_rate",
    "decomp_max_abs_residual",
    "mean_effective_lr_proxy",
    "mean_symmetry_tangent_rate",
    "mean_abs_log_ratio_rate",
    "mean_layer_radial_fraction",
    "clip_activation_rate",
    "corr_defect_effective_lr",
    "corr_defect_symmetry_tangent",
    "corr_defect_log_ratio_rate",
    "corr_defect_layer_radial_fraction",
    "corr_stoch_effective_lr",
    "corr_stoch_symmetry_tangent",
    "corr_stoch_log_ratio_rate",
    "corr_stoch_layer_radial_fraction",
    "final_loss",
    "final_abs_excursion",
    "final_abs_log_ratio_excursion",
    "max_orbit_norm",
]

PREDICTIVE_FEATURES = ["abs_defect_rate", "abs_stoch_defect_rate"]

PREDICTIVE_TARGETS: List[Tuple[str, str]] = [
    ("future_abs_log_ratio_rate", "future log-ratio rate"),
    ("future_layer_radial_fraction", "future radial fraction"),
    ("future_symmetry_tangent_rate", "future symmetry tangent"),
    ("future_abs_excursion_gain", "future excursion gain"),
]

MATCHED_STATE_TARGETS = {
    "future_abs_log_ratio_rate",
    "future_abs_excursion_gain",
}


def summarize_exact_geometry(seed_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in list(dict.fromkeys(seed_df["scenario"].tolist())):
        sub = seed_df[seed_df["scenario"] == scenario]
        payload = {"scenario": scenario, "axis": sub["axis"].iloc[0], "ensemble": int(len(sub))}
        for col in EXACT_SUMMARY_COLS:
            payload[f"{col}_mean"] = float(sub[col].mean())
            payload[f"{col}_std"] = float(sub[col].std(ddof=0))
        payload["divergence_rate"] = float(sub["diverged"].mean())
        rows.append(payload)
    return pd.DataFrame(rows)


def _axis_value(row: pd.Series) -> float:
    axis = str(row["axis"])
    if axis == "lr":
        return float(row["lr"])
    if axis == "wd":
        return float(row["weight_decay"])
    clip = float(row["grad_clip"])
    return 0.0 if (not np.isfinite(clip) or clip >= 1.0e11) else float(1.0 / max(clip, 1.0e-12))


def build_exact_predictive_windows(traj_df: pd.DataFrame, horizon_points: int = 4, stride: int | None = None) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    if traj_df.empty:
        return pd.DataFrame(rows)
    if stride is None:
        stride = horizon_points
    grouped = traj_df.sort_values(["scenario", "seed", "step"]).groupby(["scenario", "seed"], sort=False)
    for (scenario, seed), sub in grouped:
        sub = sub.reset_index(drop=True)
        if len(sub) <= horizon_points:
            continue
        max_step = float(sub["step"].max()) if len(sub) else 1.0
        for idx in range(0, len(sub) - horizon_points, stride):
            current = sub.iloc[idx]
            future = sub.iloc[idx + 1 : idx + 1 + horizon_points]
            rows.append(
                {
                    "scenario": str(scenario),
                    "seed": int(seed),
                    "axis": str(current["axis"]),
                    "lr": float(current["lr"]),
                    "weight_decay": float(current["weight_decay"]),
                    "grad_clip": float(current["grad_clip"]),
                    "axis_value": _axis_value(current),
                    "step": int(current["step"]),
                    "progress_fraction": float(current["step"] / max(max_step, 1.0)),
                    "abs_defect_rate": float(current["abs_defect_rate"]),
                    "abs_stoch_defect_rate": float(current["abs_stoch_defect_rate"]),
                    "abs_explicit_rate": float(current["abs_explicit_rate"]),
                    "effective_lr_proxy": float(current["effective_lr_proxy"]),
                    "symmetry_tangent_rate": float(current["symmetry_tangent_rate"]),
                    "abs_log_ratio_rate": float(current["abs_log_ratio_rate"]),
                    "layer_radial_fraction": float(current["layer_radial_fraction"]),
                    "orbit_norm": float(current["orbit_norm"]),
                    "clip_activated": float(current["clip_activated"]),
                    "future_abs_log_ratio_rate": float(future["abs_log_ratio_rate"].mean()),
                    "future_layer_radial_fraction": float(future["layer_radial_fraction"].mean()),
                    "future_symmetry_tangent_rate": float(future["symmetry_tangent_rate"].mean()),
                    "future_abs_excursion_gain": float(future["abs_excursion"].iloc[-1] - current["abs_excursion"]),
                }
            )
    return pd.DataFrame(rows)


def _fit_linear(features: Iterable[np.ndarray], y: np.ndarray):
    mats = [np.asarray(f, dtype=float).reshape(-1, 1) for f in features]
    X = np.column_stack([np.ones_like(y)] + mats)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _predict_linear(beta: np.ndarray, features: Iterable[np.ndarray]) -> np.ndarray:
    mats = [np.asarray(f, dtype=float).reshape(-1, 1) for f in features]
    X = np.column_stack([np.ones(mats[0].shape[0], dtype=float)] + mats)
    return X @ beta


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 1.0e-16:
        return float('nan')
    return float(1.0 - ss_res / ss_tot)


def _oos_delta_r2(axis_df: pd.DataFrame, target: str, feature: str = "abs_defect_rate") -> Dict[str, float]:
    seeds = sorted(int(s) for s in axis_df["seed"].unique().tolist())
    if len(seeds) < 8:
        return {"baseline_r2": float('nan'), "augmented_r2": float('nan'), "delta_r2": float('nan'), "n_train": 0, "n_test": 0, "n_folds": 0}

    # Use 4-fold seed blocking instead of a single even/odd split.
    seed_groups = [seeds[i::4] for i in range(4)]
    folds = []
    for i in range(4):
        test_seeds = seed_groups[i]
        train_seeds = []
        for j in range(4):
            if j != i:
                train_seeds.extend(seed_groups[j])
        folds.append((train_seeds, test_seeds))

    base_scores = []
    aug_scores = []
    train_count = []
    test_count = []
    valid_folds = 0
    for train_seeds, test_seeds in folds:
        if len(train_seeds) < 4 or len(test_seeds) < 2:
            continue
        train = axis_df[axis_df["seed"].isin(train_seeds)].copy()
        test = axis_df[axis_df["seed"].isin(test_seeds)].copy()
        if len(train) < 24 or len(test) < 12:
            continue
        y_train = train[target].to_numpy(dtype=float)
        y_test = test[target].to_numpy(dtype=float)
        if np.allclose(np.std(y_train), 0.0) or np.allclose(np.std(y_test), 0.0):
            continue
        base_train_feats = [
            train["axis_value"].to_numpy(dtype=float),
            train["effective_lr_proxy"].to_numpy(dtype=float),
            train["progress_fraction"].to_numpy(dtype=float),
            train["orbit_norm"].to_numpy(dtype=float),
        ]
        base_test_feats = [
            test["axis_value"].to_numpy(dtype=float),
            test["effective_lr_proxy"].to_numpy(dtype=float),
            test["progress_fraction"].to_numpy(dtype=float),
            test["orbit_norm"].to_numpy(dtype=float),
        ]
        aug_train_feats = base_train_feats + [train[feature].to_numpy(dtype=float)]
        aug_test_feats = base_test_feats + [test[feature].to_numpy(dtype=float)]
        beta_base = _fit_linear(base_train_feats, y_train)
        beta_aug = _fit_linear(aug_train_feats, y_train)
        base_scores.append(_r2_score(y_test, _predict_linear(beta_base, base_test_feats)))
        aug_scores.append(_r2_score(y_test, _predict_linear(beta_aug, aug_test_feats)))
        train_count.append(len(train))
        test_count.append(len(test))
        valid_folds += 1
    if valid_folds == 0:
        return {"baseline_r2": float('nan'), "augmented_r2": float('nan'), "delta_r2": float('nan'), "delta_r2_std": float('nan'), "n_train": 0, "n_test": 0, "n_folds": 0}
    base_mean = float(np.nanmean(np.asarray(base_scores, dtype=float)))
    aug_mean = float(np.nanmean(np.asarray(aug_scores, dtype=float)))
    fold_deltas = [a - b for a, b in zip(aug_scores, base_scores) if np.isfinite(a) and np.isfinite(b)]
    delta_std = float(np.std(np.asarray(fold_deltas, dtype=float), ddof=1)) if len(fold_deltas) > 1 else float('nan')
    return {
        "baseline_r2": base_mean,
        "augmented_r2": aug_mean,
        "delta_r2": float(aug_mean - base_mean) if np.isfinite(base_mean) and np.isfinite(aug_mean) else float('nan'),
        "delta_r2_std": delta_std,
        "n_train": int(np.mean(train_count)),
        "n_test": int(np.mean(test_count)),
        "n_folds": int(valid_folds),
    }


def _quantile_bucket(series: pd.Series, q: int) -> pd.Series:
    q_eff = int(min(q, max(1, series.nunique())))
    if q_eff <= 1:
        return pd.Series([0] * len(series), index=series.index)
    return pd.qcut(series.rank(method="first"), q=q_eff, labels=False, duplicates="drop")


def summarize_exact_predictive(window_df: pd.DataFrame, matched_eff_bins: int = 4, matched_progress_bins: int = 4, matched_orbit_bins: int = 3) -> Tuple[pd.DataFrame, pd.DataFrame]:
    uplift_rows: List[Dict[str, float]] = []
    gap_rows: List[Dict[str, float]] = []
    if window_df.empty:
        return pd.DataFrame(uplift_rows), pd.DataFrame(gap_rows)

    for axis in ["lr", "wd", "clip"]:
        axis_df = window_df[window_df["axis"] == axis].copy()
        if axis_df.empty:
            continue
        for feature in PREDICTIVE_FEATURES:
            for target, target_label in PREDICTIVE_TARGETS:
                stats = _oos_delta_r2(axis_df, target, feature=feature)
                uplift_rows.append(
                    {
                        "axis": axis,
                        "feature": feature,
                        "target": target,
                        "target_label": target_label,
                        "n_windows": int(len(axis_df)),
                        **stats,
                    }
                )

    grouped = window_df.groupby(["scenario", "axis"], sort=False)
    for (scenario, axis), sub in grouped:
        if len(sub) < 40:
            continue
        sub = sub.copy()
        sub["eff_bucket"] = _quantile_bucket(sub["effective_lr_proxy"], matched_eff_bins)
        sub["progress_bucket"] = _quantile_bucket(sub["progress_fraction"], matched_progress_bins)
        sub["orbit_bucket"] = _quantile_bucket(sub["orbit_norm"], matched_orbit_bins)
        sub["match_cell"] = list(zip(sub["eff_bucket"], sub["progress_bucket"], sub["orbit_bucket"]))

        cell_gaps = []
        for _, cell in sub.groupby("match_cell", sort=False):
            if len(cell) < 16:
                continue
            med = float(cell["abs_defect_rate"].median())
            lo = cell[cell["abs_defect_rate"] <= med]
            hi = cell[cell["abs_defect_rate"] > med]
            if len(lo) < 8 or len(hi) < 8:
                continue
            for target, target_label in PREDICTIVE_TARGETS:
                if target not in MATCHED_STATE_TARGETS:
                    continue
                cell_gaps.append(
                    {
                        "scenario": scenario,
                        "axis": axis,
                        "target": target,
                        "target_label": target_label,
                        "high_minus_low_gap": float(hi[target].mean() - lo[target].mean()),
                        "low_defect_mean": float(lo["abs_defect_rate"].mean()),
                        "high_defect_mean": float(hi["abs_defect_rate"].mean()),
                    }
                )
        if not cell_gaps:
            continue
        gap_rows.extend(cell_gaps)

    gap_df = pd.DataFrame(gap_rows)
    if not gap_df.empty:
        gap_df = (
            gap_df.groupby(["axis", "target", "target_label"], as_index=False)
            .agg(
                n_cells=("high_minus_low_gap", "size"),
                high_minus_low_gap_mean=("high_minus_low_gap", "mean"),
                high_minus_low_gap_std=("high_minus_low_gap", lambda x: float(np.std(np.asarray(list(x), dtype=float), ddof=0))),
                low_defect_mean=("low_defect_mean", "mean"),
                high_defect_mean=("high_defect_mean", "mean"),
            )
        )
    return pd.DataFrame(uplift_rows), gap_df


def summarize_bn_regime(seed_df: pd.DataFrame) -> pd.DataFrame:
    anchors = {}
    conv = seed_df[(seed_df["regime"] == "convergent") & (~seed_df["diverged"])]
    for wd, sub in conv.groupby("weight_decay"):
        lo = sub[sub["lr"] <= 0.20]
        base = lo if not lo.empty else sub
        anchors[float(wd)] = {
            "loss": float(base["final_val_loss"].median()),
            "err": float(base["final_val_err"].median()),
            "max_loss": float(base["max_val_loss"].median()),
        }
    global_anchor = {
        "loss": float(conv["final_val_loss"].median()) if not conv.empty else 0.55,
        "err": float(conv["final_val_err"].median()) if not conv.empty else 0.18,
        "max_loss": float(conv["max_val_loss"].median()) if not conv.empty else 0.80,
    }
    rows = []
    for scenario in list(dict.fromkeys(seed_df["scenario"].tolist())):
        sub = seed_df[seed_df["scenario"] == scenario].copy()
        wd = float(sub["weight_decay"].iloc[0])
        anchor = anchors.get(wd, global_anchor)
        damaging = (
            sub["diverged"]
            | (sub["final_val_loss"] > anchor["loss"] + 0.10)
            | (sub["final_val_err"] > anchor["err"] + 0.03)
            | (sub["max_val_loss"] > anchor["max_loss"] + 0.18)
        )
        sub["damaging"] = damaging.astype(bool)
        sub["benign_oscillatory"] = ((sub["regime"] == "oscillatory") & (~sub["damaging"])).astype(bool)
        counts = sub["regime"].value_counts().to_dict()
        dominant_regime = max(["convergent", "oscillatory", "divergent"], key=lambda name: counts.get(name, 0))
        rows.append(
            {
                "scenario": scenario,
                "lr": float(sub["lr"].iloc[0]),
                "weight_decay": wd,
                "ensemble": int(len(sub)),
                "dominant_regime": dominant_regime,
                "dominant_regime_code": int(sub["regime_code"].mode().iloc[0]),
                "convergent_rate": float((sub["regime"] == "convergent").mean()),
                "oscillatory_rate": float((sub["regime"] == "oscillatory").mean()),
                "divergent_rate": float((sub["regime"] == "divergent").mean()),
                "benign_oscillatory_rate": float(sub["benign_oscillatory"].mean()),
                "damaging_rate": float(sub["damaging"].mean()),
                "mean_periodicity_score": float(sub["periodicity_score"].mean()),
                "mean_amplitude_score": float(sub["amplitude_score"].mean()),
                "mean_zero_crossing_score": float(sub["zero_crossing_score"].mean()),
                "mean_trend_score": float(sub["trend_score"].mean()),
                "mean_edge_score": float(sub["edge_score"].mean()),
                "mean_final_val_loss": float(sub["final_val_loss"].mean()),
                "mean_final_val_err": float(sub["final_val_err"].mean()),
                "mean_tail_effective_lr_proxy": float(sub["tail_effective_lr_proxy"].mean()),
                "mean_tail_scale_drift_proxy": float(sub["tail_scale_drift_proxy"].mean()),
                "mean_tail_norm_sq": float(sub["tail_norm_sq"].mean()),
                "mean_clip_activation_rate": float(sub["clip_activation_rate"].mean()),
                "mean_max_norm_sq": float(sub["max_norm_sq"].mean()),
                "mean_max_val_loss": float(sub["max_val_loss"].mean()),
                "anchor_loss": float(anchor["loss"]),
                "anchor_err": float(anchor["err"]),
                "anchor_max_loss": float(anchor["max_loss"]),
            }
        )
    return pd.DataFrame(rows)


def _save_exact_outputs(cfg: Dict[str, Any], exact: Dict[str, Any], out_root: Path) -> Dict[str, Any]:
    exact_summary = summarize_exact_geometry(exact["seed_df"])
    exact_window_df = build_exact_predictive_windows(
        exact["traj_df"],
        horizon_points=int(cfg["exact_geometry"].get("predictive_horizon_points", 4)),
        stride=int(cfg["exact_geometry"].get("predictive_window_stride", 4)),
    )
    exact_predictive, exact_gap = summarize_exact_predictive(
        exact_window_df,
        matched_eff_bins=int(cfg["exact_geometry"].get("matched_eff_bins", 4)),
        matched_progress_bins=int(cfg["exact_geometry"].get("matched_progress_bins", 4)),
        matched_orbit_bins=int(cfg["exact_geometry"].get("matched_orbit_bins", 3)),
    )
    data_root = out_root / "data" / "scale_geometry"
    data_root.mkdir(parents=True, exist_ok=True)
    save_dataframe(data_root / "seed_metrics.csv", exact["seed_df"])
    save_dataframe(data_root / "trajectory_metrics.csv", exact["traj_df"])
    save_dataframe(data_root / "summary_metrics.csv", exact_summary)
    save_dataframe(data_root / "predictive_windows.csv", exact_window_df)
    save_dataframe(data_root / "predictive_uplift.csv", exact_predictive)
    save_dataframe(data_root / "matched_state_gaps.csv", exact_gap)
    save_json(
        data_root / "protocol_manifest.json",
        {
            "version": VERSION,
            "run_id": cfg["run_id"],
            "exact_scenarios": exact["scenarios"],
            "exact_predictive_horizon_points": int(cfg["exact_geometry"].get("predictive_horizon_points", 4)),
            "exact_predictive_window_stride": int(cfg["exact_geometry"].get("predictive_window_stride", 4)),
            "matched_eff_bins": int(cfg["exact_geometry"].get("matched_eff_bins", 4)),
            "matched_progress_bins": int(cfg["exact_geometry"].get("matched_progress_bins", 4)),
            "matched_orbit_bins": int(cfg["exact_geometry"].get("matched_orbit_bins", 3)),
        },
    )
    save_npz(data_root / "eval_steps.npz", exact_eval_steps=exact["eval_steps"])
    return {
        "exact": exact,
        "exact_summary": exact_summary,
        "exact_predictive": exact_predictive,
        "exact_gap": exact_gap,
    }


def run_exact_only_protocol(cfg: Dict[str, Any], out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    exact = run_exact_geometry(cfg["exact_geometry"], show_progress=show_progress)
    return _save_exact_outputs(cfg, exact, out_root)


def run_full_protocol(cfg: Dict[str, Any], project_root: Path, out_root: Path, show_progress: bool = True) -> Dict[str, Any]:
    # Torch/sklearn are needed only for the deferred BN lane; import lazily so
    # that exact_only reproduction does not require them.
    from .bn_regime_benchmark import run_bn_regime

    exact = run_exact_geometry(cfg["exact_geometry"], show_progress=show_progress)
    bn = run_bn_regime(cfg["bn_regime"], project_root=project_root, show_progress=show_progress)
    exact_payload = _save_exact_outputs(cfg, exact, out_root)
    bn_summary = summarize_bn_regime(bn["seed_df"])
    data_root = out_root / "data" / "scale_geometry"
    save_dataframe(data_root / "bn_seed_metrics.csv", bn["seed_df"])
    save_dataframe(data_root / "bn_trajectory_metrics.csv", bn["traj_df"])
    save_dataframe(data_root / "bn_summary_metrics.csv", bn_summary)
    save_json(
        data_root / "bn_protocol_manifest.json",
        {
            "version": VERSION,
            "run_id": cfg["run_id"],
            "bn_scenarios": bn["scenarios"],
            "dataset_cache_root": str(project_root.parents[1] / "data_cache" / "fashion_mnist"),
            "bn_device": bn["device"],
        },
    )
    eval_npz = data_root / "eval_steps.npz"
    if eval_npz.exists():
        old = np.load(eval_npz)
        save_npz(eval_npz, exact_eval_steps=old['exact_eval_steps'], bn_eval_steps=bn['eval_steps'])
    else:
        save_npz(eval_npz, exact_eval_steps=exact['eval_steps'], bn_eval_steps=bn['eval_steps'])
    return {**exact_payload, "bn": bn, "bn_summary": bn_summary}
