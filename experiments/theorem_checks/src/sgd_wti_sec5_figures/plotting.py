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

# Full-width three-panel layout for two-column reproduction.
FIGSIZE_WIDE = (7.2, 1.9)          # main-text figures (page-budget tuned)
FIGSIZE_SM = (7.2, 2.2)            # supplementary figures (no page limit)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_discrete_bridge(data, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE)
    k = data["steps"]
    kr = data["roll_steps"]

    axs[0].plot(k, data["mean_cum_drift"], color=COLOR_OBSERVED, label="observed")
    axs[0].fill_between(k, data["mean_cum_drift"] - data["cum_drift_band"],
                        data["mean_cum_drift"] + data["cum_drift_band"], color=COLOR_OBSERVED, alpha=0.15, lw=0)
    axs[0].plot(k, data["mean_cum_pred"], color=COLOR_FULL, ls="--", label="full prediction")
    axs[0].plot(k, data["mean_cum_noise"], color=COLOR_DIFFUSION, ls=":", label="noise-only")
    axs[0].set_ylabel(r"cumulative $\sum_{j\leq k}\Delta C_j/\eta$")
    axs[0].set_xlabel("SGD step")
    axs[0].legend(loc="upper left")

    ks = k[1:]  # skip step 0, where all residuals start at 0
    axs[1].semilogy(ks, data["med_abs_resid_full"][1:], color=COLOR_FULL, ls="--", label="full prediction")
    axs[1].fill_between(ks, data["q25_abs_resid_full"][1:], data["q75_abs_resid_full"][1:],
                        color=COLOR_FULL, alpha=0.15, lw=0)
    axs[1].semilogy(ks, data["med_abs_resid_diff"][1:], color=COLOR_DIFFUSION, ls=":", label="noise-only")
    axs[1].fill_between(ks, data["q25_abs_resid_diff"][1:], data["q75_abs_resid_diff"][1:],
                        color=COLOR_DIFFUSION, alpha=0.15, lw=0)
    axs[1].set_ylabel(r"$|$cum.\ residual$|$")
    axs[1].set_xlabel("SGD step")
    axs[1].legend(loc="lower right")

    roll_scale = 1.0e5
    axs[2].plot(kr, roll_scale * data["mean_roll_drift"], color=COLOR_OBSERVED, label="observed")
    axs[2].fill_between(kr, roll_scale * (data["mean_roll_drift"] - data["roll_drift_band"]),
                        roll_scale * (data["mean_roll_drift"] + data["roll_drift_band"]),
                        color=COLOR_OBSERVED, alpha=0.15, lw=0)
    axs[2].plot(kr, roll_scale * data["mean_roll_pred"], color=COLOR_FULL, ls="--", label="full prediction")
    axs[2].plot(kr, roll_scale * data["mean_roll_noise"], color=COLOR_DIFFUSION, ls=":", label="noise-only")
    axs[2].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[2].set_xlabel("SGD step")
    axs[2].set_ylabel(r"rolling drift ($\times 10^{-5}$)")
    axs[2].legend(loc="upper right")

    panel_labels(axs)
    _save(fig, out_dir / "discrete_bridge.png")


def plot_mixed_response(data, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_SM, constrained_layout=True)

    post_contact_curves = data["lag_curves"] - data["same_time_response"][:, None]
    for i, k0 in enumerate(data["pulse_steps"]):
        axs[0].plot(data["lags"], post_contact_curves[i], marker="o", ms=2.5, label=fr"$k_0={int(k0)}$")
    axs[0].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[0].set_xlabel(r"lag $\ell$")
    axs[0].set_ylabel(r"$R_C(k_0+\ell,k_0)-R_C(k_0,k_0)$")
    axs[0].legend(loc="best", ncol=2)

    axs[1].plot(data["pulse_steps"], data["same_time_response"], color=COLOR_OBSERVED, marker="o", label="measured")
    axs[1].plot(data["pulse_steps"], data["contact_prediction"], color=COLOR_FULL, ls="--", marker="s",
                label=r"$\|X(\theta_{k_0})\|^2$")
    axs[1].set_xlabel(r"kick step $k_0$")
    axs[1].set_ylabel("same-step response")
    axs[1].legend(loc="best")

    h_vals = data["pulse_h_values"]
    ratio = data["h_error_ratio"]
    for i, k0 in enumerate(data["pulse_steps"]):
        axs[2].plot(h_vals, ratio[i], marker="o", label=fr"$k_0={int(k0)}$")
    axs[2].axhline(1.0, color=COLOR_REF, lw=0.8, ls="--")
    axs[2].set_xscale("log")
    axs[2].set_ylim(0.0, 2.0)
    axs[2].set_xlabel(r"kick size $h$")
    axs[2].set_ylabel(r"lag-0 error $/\ (2/3)h^2\|X\|^2$")
    axs[2].legend(loc="best", ncol=2)

    panel_labels(axs)
    _save(fig, out_dir / "mixed_response.png")


def plot_balance_selection(data, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_SM, constrained_layout=True)
    steps = data["steps"]
    steps_pre = data["steps_pre"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for j, rho in enumerate(data["orbit_rhos"]):
        c = colors[j % len(colors)]
        t_val = data["contraction_t"][j]
        axs[0].plot(steps, data["mean_abs_ratio"][j], color=c, label=fr"$\rho_0={rho:.1f}$ ($t={t_val:.0f}$)")
        axs[0].fill_between(steps, data["mean_abs_ratio"][j] - data["band_abs_ratio"][j],
                            data["mean_abs_ratio"][j] + data["band_abs_ratio"][j], color=c, alpha=0.12, lw=0)
    axs[0].axhline(1.0, color=COLOR_REF, lw=0.8, ls="--")
    axs[0].set_xlabel("SGD step")
    axs[0].set_ylabel(r"$\langle |C_k|/|C_0| \rangle$")
    axs[0].legend(loc="lower left", ncol=1)

    for j, rho in enumerate(data["orbit_rhos"]):
        c = colors[j % len(colors)]
        axs[1].plot(steps_pre, data["mean_restoring_score"][j], color=c, alpha=0.35, lw=1.0)
        axs[1].plot(steps_pre, data["mean_restoring_pred"][j], color=c, label=fr"$\rho_0={rho:.1f}$")
    axs[1].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[1].set_xlabel("SGD step")
    axs[1].set_ylabel("predicted drift")
    axs[1].legend(loc="best", ncol=1)

    for j, rho in enumerate(data["orbit_rhos"]):
        c = colors[j % len(colors)]
        axs[2].plot(data["mean_C"][j, :-1], data["mean_restoring_pred"][j], color=c)
        axs[2].plot([data["mean_C"][j, 0]], [data["mean_restoring_pred"][j, 0]], color=c, marker="o", ls="None")
        axs[2].plot([data["mean_C"][j, -2]], [data["mean_restoring_pred"][j, -1]], color=c, marker="s", ls="None")
    axs[2].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[2].axvline(0.0, color=COLOR_REF, lw=0.8)
    axs[2].set_xlabel(r"$\langle C_k \rangle$")
    axs[2].set_ylabel("predicted restoring drift")

    panel_labels(axs)
    _save(fig, out_dir / "restoring_tendency.png")


def plot_response_closure(data, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_SM, constrained_layout=True)
    lags = data["lags"]
    kicks = data["kick_steps"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Panel (a): measured response vs hierarchy prediction vs conserved-case
    # reference, representative kick step (middle of the grid).
    j = len(kicks) // 2
    axs[0].plot(lags, data["lhs_mean"][j], color=COLOR_OBSERVED, label="measured")
    axs[0].fill_between(lags, data["lhs_mean"][j] - data["lhs_band"][j],
                        data["lhs_mean"][j] + data["lhs_band"][j], color=COLOR_OBSERVED, alpha=0.15, lw=0)
    axs[0].plot(lags, data["rhs_mean"][j], color=COLOR_FULL, ls="--", label="hierarchy")
    axs[0].plot(lags, data["noe_mean"][j], color=COLOR_DIFFUSION, ls=":", label="conserved")
    axs[0].set_xlabel(r"lag $m$")
    axs[0].set_ylabel(fr"orbit response, $k_0={int(kicks[j])}$")
    axs[0].legend(loc="upper left")

    # Panel (b): closure residual with +-2 SEM band, all kick steps.
    resid_scale = 1.0e5
    for i, k0 in enumerate(kicks):
        c = colors[i % len(colors)]
        axs[1].plot(lags, resid_scale * data["resid_mean"][i], color=c, lw=1.2, label=fr"$k_0={int(k0)}$")
        axs[1].fill_between(lags, resid_scale * (data["resid_mean"][i] - 2.0 * data["resid_sem"][i]),
                            resid_scale * (data["resid_mean"][i] + 2.0 * data["resid_sem"][i]),
                            color=c, alpha=0.12, lw=0)
    axs[1].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[1].set_xlabel(r"lag $m$")
    axs[1].set_ylabel(r"closure residual ($\times 10^{-5}$)")
    axs[1].legend(loc="lower left", ncol=1)

    # Panel (c): |z| of the conserved-case gap grows with lag while the closure
    # |z| stays within the two-sided band.
    for i, k0 in enumerate(kicks):
        c = colors[i % len(colors)]
        axs[2].semilogy(lags[1:], np.abs(data["z_naive"][i, 1:]), color=c, ls="-",
                        label=fr"$k_0={int(k0)}$")
        axs[2].semilogy(lags[1:], np.maximum(np.abs(data["z_closure"][i, 1:]), 1.0e-2),
                        color=c, ls=":", lw=1.0)
    axs[2].axhline(2.0, color=COLOR_REF, lw=0.8, ls="--")
    axs[2].set_xlabel(r"lag $m$")
    # Colors are shared with panel (b), whose legend identifies the kick steps.
    axs[2].set_ylabel(r"$|z|$")

    panel_labels(axs)
    _save(fig, out_dir / "response_closure.png")


def plot_defect_remainder(data, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True)
    eta = data["eta_values"]
    betas = data["betas"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for bi, beta in enumerate(betas):
        c = colors[bi % len(colors)]
        label = fr"$\beta={beta:g}$"
        slope = data["slopes"].get(float(beta), float("nan"))
        if beta != 0.0 and np.isfinite(slope):
            label += fr" (slope ${slope:.2f}$)"
        axs[0].loglog(eta, np.maximum(data["remainder_mean"][bi], 1.0e-18), color=c, marker="o", label=label)
    ref_idx = len(betas) - 1
    ref = data["remainder_mean"][ref_idx][len(eta) // 2] * (eta / eta[len(eta) // 2]) ** 2
    axs[0].loglog(eta, ref, ls=":", color=COLOR_REF, label=r"$\propto \eta^2$")
    axs[0].set_xlabel(r"step size $\eta$")
    axs[0].set_ylabel(r"$\|D_X^\eta - \eta[X,g_B]\|$")
    axs[0].legend(loc="lower right")

    for bi, beta in enumerate(betas):
        if beta == 0.0:
            continue
        c = colors[bi % len(colors)]
        axs[1].semilogx(eta, data["bound_ratio"][bi], color=c, marker="o", label=fr"$\beta={beta:g}$")
    axs[1].axhline(1.0, color=COLOR_REF, lw=0.8, ls="--")
    axs[1].set_ylim(0.0, 1.1)
    axs[1].set_xlabel(r"step size $\eta$")
    axs[1].set_ylabel("remainder / Taylor bound")
    axs[1].legend(loc="best")

    panel_labels(axs)
    _save(fig, out_dir / "defect_remainder.png")


def plot_observable_defect(data, out_dir: Path):
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_WIDE)
    x = np.arange(len(data["checkpoint_steps"]))
    labels = [str(int(k)) for k in data["checkpoint_steps"]]

    axs[0].errorbar(x - 0.09, data["lhs_C"], yerr=data["lhs_C_band"], color=COLOR_OBSERVED,
                    marker="o", capsize=2.5, ls="-", label=r"$\mathcal{L}_X T_\eta C$")
    axs[0].errorbar(x + 0.09, data["rhs_C"], yerr=data["rhs_C_band"], color=COLOR_FULL,
                    marker="s", capsize=2.5, ls="--", label=r"$T_\eta\|X\|^2+\Delta_X^\eta C$")
    axs[0].set_ylabel(r"$H=C$: both sides")
    axs[0].set_xlabel("checkpoint step")
    axs[0].set_xticks(x[::2])
    axs[0].set_xticklabels(labels[::2])
    axs[0].legend(loc="upper left")

    resid_scale = 1.0e6
    axs[1].errorbar(x - 0.09, resid_scale * data["residual_C"], yerr=2.0 * resid_scale * data["residual_C_sem"],
                    color=COLOR_OBSERVED, marker="o", capsize=2.5, ls="None", label=r"$H=C$")
    axs[1].errorbar(x + 0.09, resid_scale * data["residual_H"], yerr=2.0 * resid_scale * data["residual_H_sem"],
                    color=COLOR_FULL, marker="s", capsize=2.5, ls="None", label=r"$H=\|\theta\|^2/2$")
    axs[1].axhline(0.0, color=COLOR_REF, lw=0.8)
    axs[1].set_ylabel(r"closure residual")
    axs[1].set_xlabel("checkpoint step")
    axs[1].set_xticks(x[::2])
    axs[1].set_xticklabels(labels[::2])
    axs[1].legend(loc="best")

    eta = data["eta_values"]
    axs[2].loglog(eta, data["eta_resid_correct"], color=COLOR_OBSERVED, marker="o",
                  label="reported sign")
    axs[2].loglog(eta, data["eta_resid_wrong"], color=COLOR_FULL, marker="s",
                  label="opposite sign")
    axs[2].set_xlabel(r"step size $\eta$")
    axs[2].set_ylabel(r"$|\Delta_X^\eta C - \mathrm{leading}|$")
    axs[2].legend(loc="upper left")

    panel_labels(axs)
    _save(fig, out_dir / "ordinary_observable_defect.png")


def plot_exactness(trajectory, onestep, out_dir: Path):
    """Three-level comparison on the quartic Noether potential: trajectory
    coincidence of exact and second-order levels with the noise-only level
    failing, and the one-step isolation of the O(eta^3) discreteness term."""
    apply_paper_style()
    fig, axs = plt.subplots(1, 3, figsize=FIGSIZE_SM, constrained_layout=True)

    arr = trajectory["arrays"]
    obs, ex, sec, noi = (arr["cum_obs"][0], arr["cum_exact"][0],
                         arr["cum_second"][0], arr["cum_noise"][0])
    n = obs.shape[0]
    k = np.arange(obs.shape[1])
    band = obs.std(axis=0, ddof=1) / np.sqrt(n)
    axs[0].plot(k, obs.mean(0), color=COLOR_OBSERVED, label="observed")
    axs[0].fill_between(k, obs.mean(0) - band, obs.mean(0) + band,
                        color=COLOR_OBSERVED, alpha=0.15, lw=0)
    axs[0].plot(k, ex.mean(0), color=COLOR_FULL, ls="--", label="exact")
    axs[0].plot(k, sec.mean(0), color="#CC79A7", ls="-.", lw=1.1, label="second-order")
    axs[0].plot(k, noi.mean(0), color=COLOR_DIFFUSION, ls=":", label="noise-only")
    axs[0].set_xlabel("SGD step")
    axs[0].set_ylabel(r"cumulative $\Delta C_\beta/\eta$")
    axs[0].legend(loc="lower left")

    eta = onestep["eta"].to_numpy()
    axs[1].loglog(eta, onestep["mean_gap_pred"].to_numpy(), color=COLOR_REF, lw=1.0,
                  label="predicted gap")
    axs[1].errorbar(eta, onestep["mean_gap_measured"].to_numpy(),
                    yerr=onestep["mean_sem"].to_numpy(), fmt="o", color=COLOR_FULL,
                    ms=3.5, capsize=2, label="measured gap")
    guide = onestep["mean_gap_pred"].to_numpy()[-1] * (eta / eta[-1]) ** 3
    axs[1].loglog(eta, guide, color=COLOR_REF, ls="--", lw=0.8, label=r"$\eta^3$ guide")
    axs[1].set_xlabel(r"step size $\eta$")
    axs[1].set_ylabel(r"gap to second order")
    axs[1].set_xticks(list(eta[::2]))
    axs[1].set_xticklabels([f"{e:g}" for e in eta[::2]])
    axs[1].minorticks_off()
    axs[1].legend(loc="upper left")

    axs[2].semilogy(eta, np.abs(onestep["combined_z_second"].to_numpy()), "o-",
                    color="#CC79A7", label="second-order")
    axs[2].semilogy(eta, np.maximum(np.abs(onestep["combined_z_exact"].to_numpy()), 1e-2),
                    "s-", color=COLOR_FULL, label="exact")
    axs[2].axhline(2.0, color=COLOR_REF, lw=0.8, ls="--")
    axs[2].set_xlabel(r"step size $\eta$")
    axs[2].set_ylabel(r"combined $|z|$")
    axs[2].legend(loc="upper left")

    panel_labels(axs)
    _save(fig, out_dir / "exactness.png")
