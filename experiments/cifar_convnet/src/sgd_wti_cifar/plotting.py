from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .style import (
    COLOR_DIFFUSION,
    COLOR_FULL,
    COLOR_OBSERVED,
    COLOR_REF,
    apply_paper_style,
    panel_labels,
)

FIGSIZE_WIDE = (7.2, 2.2)
_METHOD_LABEL = {"sgd": "SGD", "rwbc": "rWBC", "dwc_f": "DWC-F"}
_METHOD_COLOR = {"sgd": "#0072B2", "rwbc": "#D55E00", "dwc_f": "#009E73"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_cifar(bridge, control, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE, constrained_layout=True)
    s = bridge["series"]

    for ax, ch in zip(axs[:2], ("c1", "c2")):
        ax.plot(s["step"], s[f"{ch}_cum_obs"], color=COLOR_OBSERVED, label="observed")
        ax.fill_between(s["step"], s[f"{ch}_cum_obs"] - s[f"{ch}_cum_obs_band"],
                        s[f"{ch}_cum_obs"] + s[f"{ch}_cum_obs_band"],
                        color=COLOR_OBSERVED, alpha=0.15, lw=0)
        ax.plot(s["step"], s[f"{ch}_cum_pred"], color=COLOR_FULL, ls="--", label="full prediction")
        ax.plot(s["step"], s[f"{ch}_cum_noise"], color=COLOR_DIFFUSION, ls=":", label="noise-only")
        ax.set_xlabel("SGD step")
    axs[0].set_ylabel(r"cumulative $\Delta C_1/\eta$")
    axs[1].set_ylabel(r"cumulative $\Delta C_2/\eta$")
    axs[0].legend(loc="best")

    c = control["series"]
    for m, method in enumerate(c["methods"]):
        color = _METHOD_COLOR[method]
        axs[2].plot(c["steps"], c["mean_excursion"][m], color=color, label=_METHOD_LABEL[method])
        axs[2].fill_between(c["steps"], c["mean_excursion"][m] - c["band_excursion"][m],
                            c["mean_excursion"][m] + c["band_excursion"][m], color=color, alpha=0.15, lw=0)
    axs[2].set_xlabel("SGD step")
    axs[2].set_ylabel(r"$\langle |C_{1,k} - C_{1,0}| \rangle$")
    axs[2].legend(loc="best")

    panel_labels(axs)
    _save(fig, out_dir / "cifar_convnet.png")
