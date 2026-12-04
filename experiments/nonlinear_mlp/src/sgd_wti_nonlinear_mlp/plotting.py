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

FIGSIZE_WIDE = (7.2, 2.2)
_METHOD_LABEL = {"sgd": "SGD", "rwbc": "rWBC", "dwc_f": "DWC-F"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_nonlinear_mlp(bridge, restoring, control, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE, constrained_layout=True)

    s = bridge["series"]
    axs[0].plot(s["steps"], s["cum_drift"], color=COLOR_OBSERVED, label="observed")
    axs[0].fill_between(s["steps"], s["cum_drift"] - s["cum_drift_band"],
                        s["cum_drift"] + s["cum_drift_band"], color=COLOR_OBSERVED, alpha=0.15, lw=0)
    axs[0].plot(s["steps"], s["cum_pred"], color=COLOR_FULL, ls="--", label="full prediction")
    axs[0].plot(s["steps"], s["cum_noise"], color=COLOR_DIFFUSION, ls=":", label="noise-only")
    axs[0].set_xlabel("SGD step")
    axs[0].set_ylabel(r"cumulative $\Delta C_k/\eta$")
    axs[0].legend(loc="lower left")

    r = restoring["series"]
    for j, rho in enumerate(r["rhos"]):
        axs[1].plot(r["steps"], r["mean_norm_C"][j], label=fr"$\rho_0={rho:g}$")
        axs[1].fill_between(r["steps"], r["mean_norm_C"][j] - r["band_norm_C"][j],
                            r["mean_norm_C"][j] + r["band_norm_C"][j], alpha=0.15, lw=0)
    axs[1].axhline(1.0, color=COLOR_REF, lw=0.8, ls="--")
    axs[1].set_xlabel("SGD step")
    axs[1].set_ylabel(r"$\langle C_k/C_0 \rangle$")
    axs[1].legend(loc="center right")

    c = control["series"]
    for m, method in enumerate(c["methods"]):
        axs[2].plot(c["steps"], c["mean_excursion"][m], label=_METHOD_LABEL.get(method, method))
        axs[2].fill_between(c["steps"], c["mean_excursion"][m] - c["band_excursion"][m],
                            c["mean_excursion"][m] + c["band_excursion"][m], alpha=0.15, lw=0)
    axs[2].set_xlabel("SGD step")
    axs[2].set_ylabel(r"$\langle |C_k-C_0| \rangle$")
    axs[2].legend(loc="best")

    panel_labels(axs)
    _save(fig, out_dir / "nonlinear_mlp.png")


def plot_response_closure(data, out_dir: Path):
    """Three-panel closure figure mirroring the linear-benchmark lane."""
    import numpy as np

    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE, constrained_layout=True)
    lags = data["lags"]
    kicks = data["kick_steps"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    j = 0  # early kick: largest accumulated breaking on this benchmark
    axs[0].plot(lags, data["lhs_mean"][j], color=COLOR_OBSERVED, label="measured")
    axs[0].fill_between(lags, data["lhs_mean"][j] - data["lhs_band"][j],
                        data["lhs_mean"][j] + data["lhs_band"][j], color=COLOR_OBSERVED, alpha=0.15, lw=0)
    axs[0].plot(lags, data["rhs_mean"][j], color=COLOR_FULL, ls="--", label="hierarchy")
    axs[0].plot(lags, data["noe_mean"][j], color=COLOR_DIFFUSION, ls=":", label="conserved")
    axs[0].set_xlabel(r"lag $m$")
    axs[0].set_ylabel(fr"orbit response, $k_0={int(kicks[j])}$")
    axs[0].legend(loc="upper left")

    resid_scale = 1.0e3
    for i, k0 in enumerate(kicks):
        c = colors[i % len(colors)]
        axs[1].plot(lags, resid_scale * data["resid_mean"][i], color=c, lw=1.2, label=fr"$k_0={int(k0)}$")
        axs[1].fill_between(lags, resid_scale * (data["resid_mean"][i] - 2.0 * data["resid_sem"][i]),
                            resid_scale * (data["resid_mean"][i] + 2.0 * data["resid_sem"][i]),
                            color=c, alpha=0.12, lw=0)
    axs[1].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[1].set_xlabel(r"lag $m$")
    axs[1].set_ylabel(r"closure residual ($\times 10^{-3}$)")
    axs[1].legend(loc="lower left", ncol=1)

    for i, k0 in enumerate(kicks):
        c = colors[i % len(colors)]
        axs[2].semilogy(lags[1:], np.maximum(np.abs(data["z_naive"][i, 1:]), 1.0e-2), color=c, ls="-",
                        label=fr"$k_0={int(k0)}$")
        axs[2].semilogy(lags[1:], np.maximum(np.abs(data["z_closure"][i, 1:]), 1.0e-2),
                        color=c, ls=":", lw=1.0)
    axs[2].axhline(2.0, color=COLOR_REF, lw=0.8, ls="--")
    axs[2].set_xlabel(r"lag $m$")
    axs[2].set_ylabel(r"$|z|$")

    panel_labels(axs)
    _save(fig, out_dir / "mlp_response_closure.png")
