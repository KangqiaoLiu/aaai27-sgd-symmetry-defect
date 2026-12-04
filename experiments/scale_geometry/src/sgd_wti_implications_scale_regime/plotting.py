from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .style import COLOR_REF, apply_paper_style, panel_labels

REGIME_TICKS = [0, 1, 2]
REGIME_LABELS = ["conv.", "osc.", "div."]


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _display_target(label: str) -> str:
    mapping = {
        "future log-ratio rate": r"future $|\partial_k \log$-ratio$|$",
        "future radial fraction": "future radial fraction",
        "future symmetry tangent": "future symmetry tangent",
        "future excursion gain": r"future $|C_k-C_0|$ gain",
    }
    return mapping.get(label, label)


def plot_exact_geometry(data: dict, out_dir: Path, run_id: str) -> None:
    apply_paper_style()
    df = data["exact_summary"].copy()
    scenarios = list(df["scenario"])
    x = np.arange(len(scenarios))
    fig, axs = plt.subplots(5, 1, figsize=(7.2, 9.0), constrained_layout=True)
    axs[0].bar(x - 0.21, df["mean_abs_defect_rate_mean"], width=0.42, label="total drift")
    axs[0].bar(x + 0.21, df["mean_abs_stoch_defect_rate_mean"], width=0.42, label="stochastic part")
    axs[0].set_yscale("log")
    axs[0].set_ylabel(r"mean $|\Delta C_k/\eta|$")
    axs[0].legend(loc="upper left", ncol=2)
    axs[1].bar(x, df["mean_effective_lr_proxy_mean"])
    axs[1].set_ylabel("mean eff. lr proxy")
    axs[2].bar(x, df["mean_abs_log_ratio_rate_mean"])
    axs[2].set_ylabel(r"mean $|\partial_k \log(\|a\|^2/\|b\|^2)|$")
    axs[3].bar(x, df["mean_symmetry_tangent_rate_mean"])
    axs[3].set_ylabel("mean symmetry tangent")
    axs[4].bar(x, df["clip_activation_rate_mean"])
    axs[4].set_ylabel("clip activation")
    axs[4].set_xticks(x, scenarios, rotation=25, ha="right")
    panel_labels(axs)
    _save(fig, out_dir / "scale_geometry_summary.png")


def plot_exact_geometry_traces(data: dict, out_dir: Path, run_id: str) -> None:
    apply_paper_style()
    traj = data["exact"]["traj_df"]
    scenarios = data["exact"]["scenarios"]
    chosen = []
    for prefix in ["lr=", "wd=", "clip="]:
        group = [s for s in scenarios if s.startswith(prefix)]
        if group:
            chosen.append(group[-1])
    fig, axs = plt.subplots(4, 3, figsize=(7.2, 5.6), constrained_layout=True)
    for col, scenario in enumerate(chosen[:3]):
        sub = traj[traj["scenario"] == scenario].groupby("step").mean(numeric_only=True).reset_index()
        axs[0, col].plot(sub["step"], sub["abs_defect_rate"], label="total")
        axs[0, col].plot(sub["step"], sub["abs_stoch_defect_rate"], label="stochastic", alpha=0.8)
        axs[1, col].plot(sub["step"], sub["effective_lr_proxy"])
        axs[2, col].plot(sub["step"], sub["abs_log_ratio_rate"])
        axs[3, col].plot(sub["step"], sub["symmetry_tangent_rate"])
        axs[0, col].set_title(scenario)
        axs[3, col].set_xlabel("SGD step")
    axs[0, 0].set_ylabel(r"$|\Delta C_k/\eta|$")
    axs[0, 0].legend(loc="best", fontsize=8)
    axs[1, 0].set_ylabel("eff. lr proxy")
    axs[2, 0].set_ylabel(r"$|\partial_k \log$-ratio$|$")
    axs[3, 0].set_ylabel("symmetry tangent")
    panel_labels(axs.ravel(), y=1.10)  # clear the 1e-19 offset text
    _save(fig, out_dir / "scale_geometry_traces.png")


def plot_exact_predictive_uplift(data: dict, out_dir: Path, run_id: str) -> None:
    apply_paper_style()
    df = data["exact_predictive"].copy()
    if df.empty:
        return
    targets = list(dict.fromkeys(df["target_label"].tolist()))
    has_feature = "feature" in df.columns
    fig, axs = plt.subplots(len(targets), 1, figsize=(7.2, 6.2), constrained_layout=True, squeeze=False)
    axes_order = ["lr", "wd", "clip"]
    xpos = np.arange(len(axes_order))
    feature_specs = [
        ("abs_defect_rate", "total drift", -0.21),
        ("abs_stoch_defect_rate", "stochastic part", +0.21),
    ]
    for ax, target_label in zip(axs.ravel(), targets):
        has_std = "delta_r2_std" in df.columns
        if has_feature:
            for feat, feat_label, off in feature_specs:
                sub = df[(df["target_label"] == target_label) & (df["feature"] == feat)].set_index("axis")
                vals = [float(sub.loc[a, "delta_r2"]) if a in sub.index else np.nan for a in axes_order]
                errs = [float(sub.loc[a, "delta_r2_std"]) if has_std and a in sub.index else np.nan for a in axes_order]
                ax.bar(xpos + off, vals, width=0.42, label=feat_label,
                       yerr=errs if has_std else None, capsize=2.5, error_kw={"linewidth": 0.9})
        else:
            sub = df[df["target_label"] == target_label].set_index("axis")
            vals = [float(sub.loc[a, "delta_r2"]) if a in sub.index else np.nan for a in axes_order]
            errs = [float(sub.loc[a, "delta_r2_std"]) if has_std and a in sub.index else np.nan for a in axes_order]
            ax.bar(xpos, vals, yerr=errs if has_std else None, capsize=2.5, error_kw={"linewidth": 0.9})
        ax.axhline(0.0, color=COLOR_REF, linewidth=0.8)
        ax.set_ylabel(r"$\Delta R^2_{\mathrm{test}}$")
        ax.set_xticks(xpos, [a.upper() for a in axes_order])
        ax.set_title(_display_target(target_label))
    if has_feature:
        axs.ravel()[0].legend(loc="best", ncol=2)
    panel_labels(axs.ravel())
    _save(fig, out_dir / "predictive_uplift.png")


def plot_exact_matched_state_gaps(data: dict, out_dir: Path, run_id: str) -> None:
    apply_paper_style()
    df = data["exact_gap"].copy()
    if df.empty:
        return
    targets = list(dict.fromkeys(df["target_label"].tolist()))
    fig, axs = plt.subplots(len(targets), 1, figsize=(7.4, 5.2), constrained_layout=True, squeeze=False)
    axes_order = ["lr", "wd", "clip"]
    xpos = np.arange(len(axes_order))
    for ax, target_label in zip(axs.ravel(), targets):
        sub = df[df["target_label"] == target_label].set_index("axis")
        vals = [float(sub.loc[a, "high_minus_low_gap_mean"]) if a in sub.index else np.nan for a in axes_order]
        errs = [float(sub.loc[a, "high_minus_low_gap_std"]) if a in sub.index else 0.0 for a in axes_order]
        ax.bar(xpos, vals, yerr=errs, capsize=3)
        ax.axhline(0.0, linewidth=1.0)
        ax.set_ylabel("matched gap (high-low)")
        ax.set_xticks(xpos, axes_order)
        ax.set_title(_display_target(target_label))
    panel_labels(axs.ravel())
    _save(fig, out_dir / "matched_state_gaps.png")


def _pivot(summary, value: str):
    return summary.pivot(index="weight_decay", columns="lr", values=value).sort_index(ascending=False)


def plot_bn_regime_maps(data: dict, out_dir: Path, run_id: str) -> None:
    apply_paper_style()
    summary = data["bn_summary"].copy()
    fig, axs = plt.subplots(2, 3, figsize=(11.2, 7.2), constrained_layout=True)
    specs = [
        ("dominant_regime_code", "dominant regime"),
        ("benign_oscillatory_rate", "benign oscillatory rate"),
        ("divergent_rate", "divergent rate"),
        ("damaging_rate", "damaging rate"),
        ("mean_tail_effective_lr_proxy", "tail effective lr"),
        ("mean_tail_scale_drift_proxy", "tail scale drift"),
    ]
    for ax, (col, title) in zip(axs.ravel(), specs):
        grid = _pivot(summary, col)
        im = ax.imshow(grid.values, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(grid.shape[1]), [f"{v:.3f}" for v in grid.columns])
        ax.set_yticks(range(grid.shape[0]), [f"{v:.1e}" for v in grid.index])
        ax.set_xlabel("learning rate")
        ax.set_ylabel("weight decay")
        if col == "dominant_regime_code":
            cbar = fig.colorbar(im, ax=ax, ticks=REGIME_TICKS)
            cbar.ax.set_yticklabels(REGIME_LABELS)
        else:
            fig.colorbar(im, ax=ax)
    panel_labels(axs.ravel())
    _save(fig, out_dir / "bn_regime_maps.png")


def plot_bn_regime_traces(data: dict, out_dir: Path, run_id: str) -> None:
    apply_paper_style()
    traj = data["bn"]["traj_df"]
    summary = data["bn_summary"]
    chosen = []
    buckets = [
        summary.sort_values(["benign_oscillatory_rate", "mean_edge_score"], ascending=[False, False]),
        summary.sort_values(["damaging_rate", "mean_final_val_loss"], ascending=[False, False]),
        summary.sort_values(["mean_tail_scale_drift_proxy", "mean_edge_score"], ascending=[False, False]),
    ]
    for bucket in buckets:
        for scenario in bucket["scenario"]:
            if scenario not in chosen:
                chosen.append(scenario)
                break
    fig, axs = plt.subplots(5, len(chosen), figsize=(4.4 * len(chosen), 9.2), constrained_layout=True, squeeze=False)
    for col, scenario in enumerate(chosen):
        sub = traj[traj["scenario"] == scenario].groupby("step").mean(numeric_only=True).reset_index()
        axs[0, col].plot(sub["step"], sub["train_loss"])
        axs[1, col].plot(sub["step"], sub["val_loss"])
        axs[2, col].plot(sub["step"], sub["effective_lr_proxy"])
        axs[3, col].plot(sub["step"], sub["scale_drift_proxy"])
        axs[4, col].plot(sub["step"], sub["w1_norm_sq"])
        axs[0, col].set_title(str(scenario))
        axs[4, col].set_xlabel("SGD step")
    axs[0, 0].set_ylabel("train loss")
    axs[1, 0].set_ylabel("val loss")
    axs[2, 0].set_ylabel("eff. lr proxy")
    axs[3, 0].set_ylabel("scale-drift proxy")
    axs[4, 0].set_ylabel(r"$\|W_1\|^2$")
    panel_labels(axs.ravel())
    _save(fig, out_dir / "bn_regime_traces.png")
