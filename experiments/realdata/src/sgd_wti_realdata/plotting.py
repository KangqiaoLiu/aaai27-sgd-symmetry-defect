from pathlib import Path

import matplotlib.pyplot as plt

from .style import (
    COLOR_DIFFUSION,
    COLOR_FULL,
    COLOR_OBSERVED,
    COLOR_REF,
    apply_paper_style,
    panel_labels,
)

FIGSIZE_WIDE = (7.2, 2.0)
_METHOD_LABEL = {"sgd": "SGD", "rwbc": "rWBC", "dwc_f": "DWC-F"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_realdata(bridge, control, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE)

    s = bridge["series"]
    axs[0].plot(s["steps"], s["cum_drift"], color=COLOR_OBSERVED, label="observed")
    axs[0].fill_between(s["steps"], s["cum_drift"] - s["cum_drift_band"],
                        s["cum_drift"] + s["cum_drift_band"], color=COLOR_OBSERVED, alpha=0.15, lw=0)
    axs[0].plot(s["steps"], s["cum_pred"], color=COLOR_FULL, ls="--", label="full prediction")
    axs[0].plot(s["steps"], s["cum_noise"], color=COLOR_DIFFUSION, ls=":", label="noise-only")
    axs[0].set_xlabel("SGD step")
    axs[0].set_ylabel(r"cumulative $\Delta C_k/\eta$")
    axs[0].legend(loc="upper center")

    ax0t = axs[0].twinx()
    ax0t.plot(s["steps"], s["loss"], color=COLOR_REF, lw=1.0, alpha=0.8)
    ax0t.set_ylabel("train loss", color=COLOR_REF)
    ax0t.tick_params(axis="y", colors=COLOR_REF)
    ax0t.spines["right"].set_visible(True)
    ax0t.spines["right"].set_color(COLOR_REF)
    ax0t.grid(False)

    axs[1].plot(s["steps"], s["cum_drift"] - s["cum_pred"], color=COLOR_FULL, label="full prediction")
    axs[1].plot(s["steps"], s["cum_drift"] - s["cum_noise"], color=COLOR_DIFFUSION, label="noise-only")
    axs[1].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[1].set_xlabel("SGD step")
    axs[1].set_ylabel("cumulative residual")
    axs[1].legend(loc="center left")

    c = control["series"]
    exc_scale = 1.0e3
    for m, method in enumerate(c["methods"]):
        axs[2].plot(c["steps"], exc_scale * c["mean_excursion"][m], label=_METHOD_LABEL.get(method, method))
        axs[2].fill_between(c["steps"], exc_scale * (c["mean_excursion"][m] - c["band_excursion"][m]),
                            exc_scale * (c["mean_excursion"][m] + c["band_excursion"][m]), alpha=0.15, lw=0)
    axs[2].set_xlabel("SGD step")
    axs[2].set_ylabel(r"$\langle |C_k-C_0| \rangle$ ($\times 10^{-3}$)")
    axs[2].legend(loc="upper left")

    panel_labels(axs)
    _save(fig, out_dir / "realdata_fashion.png")
