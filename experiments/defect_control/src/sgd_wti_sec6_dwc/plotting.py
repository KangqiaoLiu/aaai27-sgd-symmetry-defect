from pathlib import Path

import matplotlib.pyplot as plt

from .style import COLOR_REF, apply_paper_style, panel_labels

FIGSIZE_WIDE = (7.2, 2.2)
_METHOD_LABEL = {
    "sgd": "SGD", "rwbc": "rWBC", "dwc_f": "DWC-F",
    "dwc_a": "DWC-A", "dwc_o": "DWC-O", "dwc_f_ind": "DWC-F-ind",
}


def _label(name: str) -> str:
    base = name.rsplit("_a", 1)[0] if name.startswith(("rwbc", "dwc")) else name
    return _METHOD_LABEL.get(base, _METHOD_LABEL.get(name, name))


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_dwc_main(data, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE, constrained_layout=True)
    methods = list(data["methods"])
    selected = set(data["selected_labels"].tolist())
    steps = data["steps"]
    eval_steps = data["eval_steps"]

    for m, method in enumerate(methods):
        if method not in selected:
            continue
        lab = _label(method)
        axs[0].plot(steps, data["mean_abs_excursion"][m], label=lab)
        axs[0].fill_between(steps, data["mean_abs_excursion"][m] - data["band_abs_excursion"][m],
                            data["mean_abs_excursion"][m] + data["band_abs_excursion"][m], alpha=0.12, lw=0)
        axs[1].plot(eval_steps, data["mean_abs_full_score"][m], label=lab)
        axs[1].fill_between(eval_steps, data["mean_abs_full_score"][m] - data["band_abs_full_score"][m],
                            data["mean_abs_full_score"][m] + data["band_abs_full_score"][m], alpha=0.12, lw=0)
        axs[2].plot(eval_steps, data["mean_full_loss"][m], label=lab)
        axs[2].fill_between(eval_steps, data["mean_full_loss"][m] - data["band_full_loss"][m],
                            data["mean_full_loss"][m] + data["band_full_loss"][m], alpha=0.12, lw=0)
    axs[0].set_xlabel("SGD step")
    axs[0].set_ylabel(r"$\langle |C_k-C_0| \rangle$")
    axs[0].legend(loc="upper left")
    axs[1].set_xlabel("SGD step")
    axs[1].set_ylabel(r"$|s_k^{\mathrm{full}}|$")
    axs[2].set_xlabel("SGD step")
    axs[2].set_ylabel("full-batch loss")

    panel_labels(axs)
    _save(fig, out_dir / "dwc_trajectories.png")


def plot_dwc_summary(data, out_dir: Path):
    apply_paper_style()
    summary = data["summary_df"].copy()
    summary = summary[summary["family"] != "sgd"].reset_index(drop=True)

    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE, constrained_layout=True)
    for family in ["rwbc", "dwc_f", "dwc_o", "dwc_a"]:
        sub = summary[summary["family"] == family]
        lab = _METHOD_LABEL.get(family, family)
        axs[0].plot(sub["alpha"], sub["paired_auc_abs_excursion_ratio_vs_sgd"], marker="o", label=lab)
        axs[1].plot(sub["alpha"], sub["paired_mean_abs_raw_drift_ratio_vs_sgd"], marker="o", label=lab)
        axs[2].plot(sub["alpha"], sub["paired_final_abs_full_score_ratio_vs_sgd"], marker="o", label=lab)
    for ax in axs:
        ax.axhline(1.0, color=COLOR_REF, lw=0.8, ls="--")
        ax.set_xlabel(r"gain $\alpha$")
    axs[0].set_yscale("log")
    axs[0].set_ylabel(r"AUC $|C_k-C_0|$ ratio")
    axs[0].legend(loc="best", ncol=2)
    axs[1].set_yscale("log")
    axs[1].set_ylabel(r"mean $|\Delta C|/\eta$ ratio")
    axs[2].set_ylabel(r"final $|s^{\mathrm{full}}|$ ratio")

    panel_labels(axs)
    _save(fig, out_dir / "dwc_summary.png")
