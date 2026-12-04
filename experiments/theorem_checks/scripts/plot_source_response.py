"""Figure for the source-dependent response-current measurement (P1-3).

Rendered in the shared paper style (Okabe-Ito palette, bold panel tags,
standard two-column figure size and resolution) so it is visually
indistinguishable from the other figures in the paper.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "experiments" / "theorem_checks" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from sgd_wti_sec5_figures.style import apply_paper_style, panel_labels  # noqa: E402
from sgd_wti_sec5_figures.plotting import FIGSIZE_SM, _save  # noqa: E402

D = REPO / "data" / "theorem_checks" / "source_response"
df = pd.read_csv(D / "current_profile.csv")
summ = json.load(open(D / "summary.json"))

# Two kick-target times, rendered in two colorblind-safe Okabe-Ito hues.
TAU_COLOR = {40: "#0072B2", 60: "#D55E00"}
REF = "#7a7a7a"

apply_paper_style()
fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_SM, constrained_layout=True)
for tau, col in TAU_COLOR.items():
    d = df[df.tau == tau]
    contact = summ["per_tau"][str(tau)]["contact"]
    axs[0].plot(d.k, d.G_lhs_force, "-", color=col, label=fr"$\tau={tau}$ force")
    axs[0].plot(d.k, d.G_rhs_adjoint, "--", color=col, alpha=0.7, label=fr"$\tau={tau}$ adjoint")
    axs[0].axhline(contact, color=col, ls=":", lw=0.8)
    axs[1].plot(d.k, d.conserved_gap, "-", color=col, label=fr"$\tau={tau}$")
    axs[2].plot(d.k, np.abs(d.z_conserved), "-", color=col, label=fr"$\tau={tau}$ conserved")
    axs[2].plot(d.k, np.abs(d.z_closure), ":", color=col, alpha=0.75, label=fr"$\tau={tau}$ closure")

axs[0].set_xlabel(r"injection step $k$")
axs[0].set_ylabel(r"$\langle Q_X(k)\,C(\theta_\tau)\rangle$")
axs[0].legend(loc="lower center", ncol=1)

axs[1].axhline(0.0, color=REF, lw=0.8)
axs[1].set_xlabel(r"injection step $k$")
axs[1].set_ylabel("non-conservation gap")
axs[1].legend(loc="upper left")

axs[2].axhline(2.0, color=REF, lw=0.8, ls="--")
axs[2].set_xlabel(r"injection step $k$")
axs[2].set_ylabel(r"$|z|$")
axs[2].legend(loc="upper left")

panel_labels(axs)
_save(fig, D / "source_response_current.png")
print("wrote", D / "source_response_current.png")
