"""Shared publication figure style (self-contained, no external style packages).

The palette is the Okabe-Ito colorblind-safe set. Typography, spines, grid, and
legend defaults are tuned for two-column conference reproduction at native size.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

# Okabe-Ito colorblind-safe palette, ordered for line-plot legibility.
OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

# Semantic colors reused across figures for the recurring three-way comparison.
COLOR_OBSERVED = "#0d1a26"   # near-black, the measured quantity
COLOR_FULL = "#D55E00"       # vermillion, the full finite-step prediction
COLOR_DIFFUSION = "#009E73"  # green, the diffusion-only term
COLOR_REF = "#7a7a7a"        # gray, reference lines and guides


def apply_paper_style() -> None:
    plt.style.use("default")
    mpl.rcParams.update({
        # typography
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 11.0,
        "axes.labelsize": 11.0,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 10.0,
        # axes and spines
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#111111",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=OKABE_ITO),
        "axes.axisbelow": True,
        # grid (light, quiet)
        "axes.grid": True,
        "grid.color": "#c9c9c9",
        "grid.alpha": 0.6,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        # ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        # lines and markers
        "lines.linewidth": 1.5,
        "lines.markersize": 3.6,
        "lines.markeredgewidth": 0.6,
        # legend
        "legend.frameon": True,
        "legend.framealpha": 0.8,
        "legend.facecolor": "white",
        "legend.edgecolor": "none",
        "legend.fancybox": False,
        "legend.borderpad": 0.22,
        "legend.handlelength": 1.0,
        "legend.handletextpad": 0.35,
        "legend.columnspacing": 0.8,
        "legend.labelspacing": 0.18,
        "legend.borderaxespad": 0.2,
        # figure and output
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.constrained_layout.use": True,
    })


def panel_labels(axs, labels=None, x=-0.02, y=1.04, fontsize=11):
    """Bold (a), (b), ... panel tags placed just above each axes."""
    if labels is None:
        labels = [f"({chr(97 + i)})" for i in range(len(axs))]
    for ax, lab in zip(axs, labels):
        ax.text(
            x, y, lab, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=fontsize, fontweight="bold",
        )
