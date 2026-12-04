"""Generate tables/numbers.tex from the final data files.

Every experimental number quoted in the manuscript is defined here as a LaTeX
macro computed directly from data/, so the text cannot drift from the shipped
data.  Run from the repository root:

    python3 tools/make_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "tables" / "numbers.tex"
OUT.parent.mkdir(parents=True, exist_ok=True)


def sci(x: float, digits: int = 2) -> str:
    """1.49e-3 -> '1.49\\times 10^{-3}' (math-mode payload)."""
    if x == 0.0 or not np.isfinite(x):
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    mant = x / 10.0**exp
    mant = round(mant, digits)
    if abs(mant) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{digits}f}\\times 10^{{{exp}}}"


def fx(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}"


def pct(x: float, digits: int = 2) -> str:
    return f"{100.0 * x:.{digits}f}\\%"


def wilson(k: int, n: int, z: float = 1.96) -> str:
    """Wilson 95% CI for a binomial proportion k/n, as a LaTeX interval string."""
    if n == 0:
        return "[0,1]"
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return f"[{lo:.2f}, {hi:.2f}]"


macros: dict[str, str] = {}


def add(name: str, value: str) -> None:
    macros[name] = value


# ---------------- bridge ----------------
s = pd.read_csv(DATA / "theorem_checks/discrete_bridge/series.csv")
r = pd.read_csv(DATA / "theorem_checks/discrete_bridge/rolling.csv")
meta = json.load(open(DATA / "theorem_checks/discrete_bridge/meta.json"))
cum_obs = float(s["cumulative_observed_drift"].iloc[-1])
cum_pred = float(s["cumulative_predicted_total"].iloc[-1])
cum_diff = float(s["cumulative_noise_term"].iloc[-1])
add("NumBridgeEnsemble", str(int(meta["ensemble"])))
add("NumBridgeCumObs", sci(cum_obs))
add("NumBridgeCumPred", sci(cum_pred))
add("NumBridgeCumDiff", sci(cum_diff))
add("NumBridgeDiffShortfall", fx(cum_obs / cum_diff, 1))
add("NumBridgeRelCum", pct(meta["cumulative_rel_rmse_total"], 1))
add("NumBridgeRelCumDiff", pct(meta["cumulative_rel_rmse_diffusion"], 0))
add("NumBridgeRelRoll", pct(meta["rolling_rel_rmse_total"], 0))
add("NumBridgeRelRollDiff", pct(meta["rolling_rel_rmse_diffusion"], 0))
add("NumBridgeRelRaw", pct(meta["raw_rel_rmse_total"], 0))
add("NumBridgeCorrCum", fx(meta["cumulative_corr_total"], 3))
obs = r[[c for c in r.columns if c.startswith("window_mean_observed")][0]].to_numpy()
pre = r[[c for c in r.columns if c.startswith("window_mean_predicted")][0]].to_numpy()
noi = r[[c for c in r.columns if c.startswith("window_mean_noise")][0]].to_numpy()
add("NumBridgeRollAbsFull", sci(float(np.sqrt(np.mean((obs - pre) ** 2)))))
add("NumBridgeRollAbsDiff", sci(float(np.sqrt(np.mean((obs - noi) ** 2)))))

# Seed-robust paired bridge statistics, computed from the shipped per-seed
# arrays.  These are the headline form of the tracking claim: the ensemble-mean
# shortfall ratio divides two means that are each small against the seed-to-seed
# spread, whereas the paired per-seed statistics are stable.
barr = np.load(DATA / "theorem_checks/discrete_bridge/arrays.npz")
cd_seed = barr["all_cum_drift"]
cp_seed = barr["all_cum_pred"]
cn_seed = barr["all_cum_noise"]
n_seed = cd_seed.shape[0]
rmse_full_seed = np.sqrt(np.mean((cd_seed - cp_seed) ** 2, axis=1))
rmse_diff_seed = np.sqrt(np.mean((cd_seed - cn_seed) ** 2, axis=1))
add("NumBridgeSeedFullWins", str(int(np.sum(rmse_full_seed < rmse_diff_seed))))
add("NumBridgeSeedTotal", str(int(n_seed)))
add("NumBridgeSeedRmseRatioMedian", fx(float(np.median(rmse_full_seed / rmse_diff_seed)), 2))
# ratio of the per-seed median absolute cumulative errors at the median step
_med_full = np.median(np.abs(cd_seed - cp_seed), axis=0)
_med_diff = np.median(np.abs(cd_seed - cn_seed), axis=0)
_mid = _med_full.shape[0] // 2
add("NumBridgeMedErrRatioMid", fx(float(_med_diff[_mid] / _med_full[_mid]), 1))
shortfall_seed = np.abs(cd_seed[:, -1]) / np.abs(cn_seed[:, -1])
add("NumBridgeSeedShortfallMedian", fx(float(np.median(shortfall_seed)), 1))
add("NumBridgeSeedShortfallQLow", fx(float(np.percentile(shortfall_seed, 25)), 1))
add("NumBridgeSeedShortfallQHigh", fx(float(np.percentile(shortfall_seed, 75)), 1))
corr_seed = np.array([np.corrcoef(cd_seed[i], cp_seed[i])[0, 1] for i in range(n_seed)])
add("NumBridgeSeedCorrMedian", fx(float(np.median(corr_seed)), 3))
resid_end = cd_seed[:, -1] - cp_seed[:, -1]
add("NumBridgeEndResidT", fx(float(resid_end.mean() / (resid_end.std(ddof=1) / np.sqrt(n_seed))), 2))

# ---------------- multi-step response closure ----------------
rc = pd.read_csv(DATA / "theorem_checks/response_closure/series.csv")
rcm = json.load(open(DATA / "theorem_checks/response_closure/meta.json"))
add("NumClosureMaxAbsZ", fx(rcm["max_abs_z_closure_positive_lag"], 2))
add("NumClosureConservedZMax", fx(rcm["max_abs_z_conserved_final_lag"], 0))
add("NumClosureConservedRelGapMax", pct(rcm["conserved_rel_gap_final_lag_max"], 1))
add("NumClosureCrnResid", sci(rcm["crn_max_rel_residual"], 1))
add("NumClosureMaxLag", str(int(rc["lag"].max())))
add("NumClosureEnsemble", str(int(rcm["ensemble"])))
add("NumClosureProbes", str(int(rcm["probes_lhs"])))
mid_kick = sorted(rc["kick_step"].unique())[len(rc["kick_step"].unique()) // 2]
rc_mid = rc[(rc["kick_step"] == mid_kick) & (rc["lag"] == rc["lag"].max())].iloc[0]
add("NumClosureMidKick", str(int(mid_kick)))
add("NumClosureMidConservedZ", fx(abs(rc_mid["z_conserved_gap"]), 1))
late_kick = sorted(rc["kick_step"].unique())[-1]
add("NumClosureLateKick", str(int(late_kick)))
# Permutation calibration of the max-|z| closure statistic: sign-flip each
# seed's full residual vector (preserving within-seed lag/kick correlation),
# recompute max |z| over positive lags, and report the null 95th percentile
# and the p-value of the observed maximum.
rca = np.load(DATA / "theorem_checks/response_closure/arrays.npz")
resid = rca["lhs_seed"] - rca["rhs_seed"]          # (seeds, kicks, lags)
resid = resid[:, :, 1:]
n_seed_rc = resid.shape[0]

def _max_abs_z(r):
    sem = r.std(axis=0, ddof=1) / np.sqrt(n_seed_rc)
    return float(np.max(np.abs(r.mean(axis=0) / sem)))

obs_max_z = _max_abs_z(resid)
rng_perm = np.random.default_rng(0)
null_max = np.empty(20000)
for i in range(20000):
    signs = rng_perm.choice([-1.0, 1.0], size=n_seed_rc)
    null_max[i] = _max_abs_z(resid * signs[:, None, None])
add("NumClosureMaxZPermP", fx(float(np.mean(null_max >= obs_max_z)), 2))
add("NumClosureMaxZPermNinetyFive", fx(float(np.percentile(null_max, 95)), 2))

early_kick = sorted(rc["kick_step"].unique())[0]
rc_early = rc[(rc["kick_step"] == early_kick) & (rc["lag"] == rc["lag"].max())].iloc[0]
add("NumClosureEarlyConservedZ", fx(abs(rc_early["z_conserved_gap"]), 2))

# ---------------- defect remainder (nonlinear generator) ----------------
dr = pd.read_csv(DATA / "theorem_checks/defect_remainder/remainder_scaling.csv")
drm = json.load(open(DATA / "theorem_checks/defect_remainder/meta.json"))
nl_slopes = [v for k, v in drm["slopes"].items() if float(k) != 0.0]
add("NumRemainderSlopeMin", fx(min(nl_slopes), 2))
add("NumRemainderSlopeMax", fx(max(nl_slopes), 2))
add("NumRemainderLinearFloor", sci(drm["linear_floor_max"], 1))
add("NumRemainderMaxBoundRatio", fx(drm["max_bound_ratio_nonlinear"], 4))
add("NumRemainderBetaMax", f"{dr['beta'].max():g}")

# ---------------- mixed response / truncation ----------------
m = pd.read_csv(DATA / "theorem_checks/mixed_response/summary.csv")
t = pd.read_csv(DATA / "theorem_checks/mixed_response/truncation_calibration.csv")
add("NumMixedContactMin", fx(m["contact_prediction"].min(), 2))
add("NumMixedContactMax", fx(m["contact_prediction"].max(), 2))
add("NumMixedMaxRatioDev", sci(float((t["error_over_truncation"] - 1.0).abs().max()), 1))
add("NumMixedHValues", ", ".join(f"{h:g}" for h in sorted(t["pulse_h"].unique(), reverse=True)))

# ---------------- observable defect ----------------
o = pd.read_csv(DATA / "theorem_checks/ordinary_observable_defect/summary.csv")
om = json.load(open(DATA / "theorem_checks/ordinary_observable_defect/meta.json"))
e = pd.read_csv(DATA / "theorem_checks/ordinary_observable_defect/eta_scaling.csv")
add("NumDefectMaxAbsZC", fx(o["z_C"].abs().max(), 2))
add("NumDefectMaxAbsZH", fx(o["z_H"].abs().max(), 2))
add("NumDefectMaxAbsZ", fx(max(o["z_C"].abs().max(), o["z_H"].abs().max()), 2))
add("NumDefectMaxAbsResidC", sci(float(o["residual_C"].abs().max()), 1))
add("NumDefectSignalMin", fx(o["lhs_C"].min(), 2))
add("NumDefectSignalMax", fx(o["lhs_C"].max(), 2))
add("NumEtaSlopeCorrect", fx(om["eta_slope_correct"], 2))
add("NumEtaSlopeWrong", fx(om["eta_slope_wrong"], 2))
base = e.iloc[(e["eta"] - 0.025).abs().argsort().iloc[0]]
add("NumEtaWrongOverCorrectBase", fx(float(base["resid_wrong_sign"] / base["resid_correct_sign"]), 0))
add("NumEtaGridMin", f"{e['eta'].min():g}")
add("NumEtaGridMax", f"{e['eta'].max():g}")

# ---------------- restoring tendency ----------------
c = pd.read_csv(DATA / "theorem_checks/restoring_tendency/contraction_stats.csv")
rm = json.load(open(DATA / "theorem_checks/restoring_tendency/meta.json"))
nz = c[c["rho"].abs() > 1e-12]
add("NumRestoreContractMin", pct(nz["contraction_mean"].min(), 2))
add("NumRestoreContractMax", pct(nz["contraction_mean"].max(), 2))
add("NumRestoreTMin", fx(nz["contraction_t"].min(), 0))
add("NumRestoreTMax", fx(nz["contraction_t"].max(), 0))
zero = c[c["rho"].abs() <= 1e-12]
add("NumRestoreZeroContract", pct(float(zero["contraction_mean"].iloc[0]), 1))
add("NumRestoreZeroT", fx(float(zero["contraction_t"].iloc[0]), 1))
add("NumRestoreCorr", fx(rm["score_pred_corr"], 3))

# ---------------- defect-aware control ----------------
d = pd.read_csv(DATA / "defect_control/summary_metrics.csv").set_index("method")


def dwc(method: str, prefix: str) -> None:
    row = d.loc[method]
    add(f"Num{prefix}Auc", fx(row["paired_auc_abs_excursion_ratio_vs_sgd"], 3))
    add(f"Num{prefix}Drift", fx(row["paired_mean_abs_raw_drift_ratio_vs_sgd"], 3))
    add(f"Num{prefix}LossGap", sci(row["paired_final_loss_gap_vs_sgd"], 1))
    add(f"Num{prefix}Score", fx(row["paired_final_abs_full_score_ratio_vs_sgd"], 3))


dwc("dwc_f_a1.00", "DwcF")
dwc("dwc_a_a0.75", "DwcA")
dwc("rwbc_a1.00", "Rwbc")
add("NumDwcOAucMax", fx(d.loc["dwc_o_a1.00", "paired_auc_abs_excursion_ratio_vs_sgd"], 0))
add("NumDwcODriftMax", fx(d.loc["dwc_o_a1.00", "paired_mean_abs_raw_drift_ratio_vs_sgd"], 0))
add("NumDwcOLossGapMax", sci(d.loc["dwc_o_a1.00", "paired_final_loss_gap_vs_sgd"], 1))
# Independent-mini-batch drift-signal controller, operating point alpha=1.
add("NumDwcFIndAuc", fx(d.loc["dwc_f_ind_a1.00", "paired_auc_abs_excursion_ratio_vs_sgd"], 3))
add("NumDwcFIndDrift", fx(d.loc["dwc_f_ind_a1.00", "paired_mean_abs_raw_drift_ratio_vs_sgd"], 3))

# ---------------- scale geometry ----------------
g = pd.read_csv(DATA / "scale_geometry/summary_metrics.csv").set_index("scenario")


def pick(scenario: str, col: str) -> float:
    return float(g.loc[scenario, col])


add("NumScaleWdZeroDefect", sci(pick("wd=0.0e+00", "mean_abs_defect_rate_mean")))
add("NumScaleWdMaxDefect", sci(pick("wd=2.0e-03", "mean_abs_defect_rate_mean")))
add("NumScaleWdZeroStoch", sci(pick("wd=0.0e+00", "mean_abs_stoch_defect_rate_mean")))
add("NumScaleWdMaxStoch", sci(pick("wd=2.0e-03", "mean_abs_stoch_defect_rate_mean")))
add("NumScaleWdMaxExplicit", sci(pick("wd=2.0e-03", "mean_abs_explicit_rate_mean")))
add("NumScaleWdZeroExcur", sci(pick("wd=0.0e+00", "final_abs_excursion_mean")))
add("NumScaleWdMaxExcur", fx(pick("wd=2.0e-03", "final_abs_excursion_mean"), 2))
wd_rows = [f"wd={w}" for w in ("2.0e-04", "8.0e-04", "2.0e-03")]
tangent_corrs = [pick(s_, "corr_defect_symmetry_tangent_mean") for s_ in wd_rows]
add("NumScaleWdTangentCorrA", fx(tangent_corrs[0], 2))
add("NumScaleWdTangentCorrB", fx(tangent_corrs[1], 2))
add("NumScaleWdTangentCorrC", fx(tangent_corrs[2], 2))
stoch_eff = [pick(s_, "corr_stoch_effective_lr_mean") for s_ in g.index]
add("NumScaleStochEffCorrMin", fx(min(x for x in stoch_eff if np.isfinite(x)), 2))
add("NumScaleStochEffCorrMax", fx(max(x for x in stoch_eff if np.isfinite(x)), 2))
add("NumScaleLrMinDefect", sci(pick("lr=0.020", "mean_abs_defect_rate_mean")))
add("NumScaleLrMaxDefect", sci(pick("lr=0.120", "mean_abs_defect_rate_mean")))
add("NumScaleLrMinEff", sci(pick("lr=0.020", "mean_effective_lr_proxy_mean")))
add("NumScaleLrMaxEff", sci(pick("lr=0.120", "mean_effective_lr_proxy_mean")))
add("NumScaleLrMinExcur", sci(pick("lr=0.020", "final_abs_excursion_mean")))
add("NumScaleLrMaxExcur", sci(pick("lr=0.120", "final_abs_excursion_mean")))
add("NumScaleClipRate", fx(pick("clip=0.25", "clip_activation_rate_mean"), 3))
add("NumScaleClipDefectOpen", sci(pick("clip=inf", "mean_abs_defect_rate_mean")))
add("NumScaleClipDefectTight", sci(pick("clip=0.25", "mean_abs_defect_rate_mean")))
add("NumScaleClipExcurOpen", sci(pick("clip=inf", "final_abs_excursion_mean")))
add("NumScaleClipExcurTight", sci(pick("clip=0.25", "final_abs_excursion_mean")))
add("NumScaleClipEffOpen", sci(pick("clip=inf", "mean_effective_lr_proxy_mean")))
add("NumScaleClipEffTight", sci(pick("clip=0.25", "mean_effective_lr_proxy_mean")))

u = pd.read_csv(DATA / "scale_geometry/predictive_uplift.csv")
uu = u.set_index(["axis", "feature", "target"])


def uplift(axis: str, feature: str, target: str) -> float:
    return float(uu.loc[(axis, feature, target), "delta_r2"])


add("NumUpliftClipExcur", fx(uplift("clip", "abs_defect_rate", "future_abs_excursion_gain"), 3))
add("NumUpliftLrExcur", fx(uplift("lr", "abs_defect_rate", "future_abs_excursion_gain"), 3))
add("NumUpliftWdExcur", fx(uplift("wd", "abs_defect_rate", "future_abs_excursion_gain"), 3))
add("NumUpliftWdExcurStoch", fx(uplift("wd", "abs_stoch_defect_rate", "future_abs_excursion_gain"), 4))
add("NumUpliftClipLogRatio", fx(uplift("clip", "abs_defect_rate", "future_abs_log_ratio_rate"), 3))


def uplift_std(axis: str, feature: str, target: str) -> float:
    return float(uu.loc[(axis, feature, target), "delta_r2_std"])


add("NumUpliftClipExcurStd", fx(uplift_std("clip", "abs_defect_rate", "future_abs_excursion_gain"), 3))
add("NumUpliftLrExcurStd", fx(uplift_std("lr", "abs_defect_rate", "future_abs_excursion_gain"), 3))
add("NumUpliftWdExcurStd", fx(uplift_std("wd", "abs_defect_rate", "future_abs_excursion_gain"), 3))
add("NumUpliftWdExcurStochStd", fx(uplift_std("wd", "abs_stoch_defect_rate", "future_abs_excursion_gain"), 4))

# ---------------- nonlinear ReLU MLP validation ----------------
bm = json.load(open(DATA / "nonlinear_mlp/bridge/meta.json"))
add("NumMlpBridgeEnsemble", str(int(bm["ensemble_kept"])))
add("NumMlpBridgeCumObs", fx(bm["cumulative_obs"], 2))
add("NumMlpBridgeCumPred", fx(bm["cumulative_pred"], 2))
add("NumMlpBridgeCumDiff", fx(bm["cumulative_noise"], 2))
add("NumMlpDiffShortfall", fx(bm["diffusion_shortfall"], 1))
add("NumMlpRelCum", pct(bm["cumulative_rel_rmse_total"], 1))
add("NumMlpRelCumDiff", pct(bm["cumulative_rel_rmse_diffusion"], 0))
add("NumMlpCorrCum", fx(bm["cumulative_corr_total"], 4))

rs = pd.read_csv(DATA / "nonlinear_mlp/restoring/contraction_stats.csv").set_index("rho")
add("NumMlpNetDriftNeg", fx(rs.loc[-0.6, "net_drift_mean"], 2))
add("NumMlpNetDriftNegT", fx(rs.loc[-0.6, "net_drift_t"], 0))
add("NumMlpNetDriftZero", fx(rs.loc[0.0, "net_drift_mean"], 2))
add("NumMlpNetDriftZeroT", fx(abs(rs.loc[0.0, "net_drift_t"]), 1))
add("NumMlpNetDriftPos", fx(rs.loc[0.6, "net_drift_mean"], 1))
add("NumMlpNetDriftPosT", fx(abs(rs.loc[0.6, "net_drift_t"]), 0))
add("NumMlpDriftPredCorrMin", fx(rs["drift_pred_corr"].min(), 3))

cs = pd.read_csv(DATA / "nonlinear_mlp/control/summary_metrics.csv").set_index("method")
add("NumMlpRwbcAuc", fx(cs.loc["rwbc", "paired_auc_abs_excursion_ratio_vs_sgd"], 3))
add("NumMlpRwbcDrift", fx(cs.loc["rwbc", "paired_mean_abs_raw_drift_ratio_vs_sgd"], 3))
add("NumMlpRwbcLossGap", sci(cs.loc["rwbc", "paired_final_loss_gap_vs_sgd"], 1))
add("NumMlpDwcFAuc", fx(cs.loc["dwc_f", "paired_auc_abs_excursion_ratio_vs_sgd"], 3))
add("NumMlpDwcFDrift", fx(cs.loc["dwc_f", "paired_mean_abs_raw_drift_ratio_vs_sgd"], 3))
add("NumMlpDwcFLossGap", sci(cs.loc["dwc_f", "paired_final_loss_gap_vs_sgd"], 1))

# ---------------- nonlinear MLP response closure ----------------
mc = json.load(open(DATA / "nonlinear_mlp/response_closure/meta.json"))
add("NumMlpClosureEnsemble", str(int(mc["ensemble"])))
add("NumMlpClosureMaxLag", str(int(mc["max_lag"])))
add("NumMlpClosureKicks", ", ".join(str(int(k)) for k in mc["kick_steps"]))
add("NumMlpClosureMaxAbsZ", fx(mc["max_abs_z_closure_positive_lag"], 2))
add("NumMlpClosureCrnResid", sci(mc["crn_max_rel_residual"], 1))
mca = np.load(DATA / "nonlinear_mlp/response_closure/arrays.npz")
mc_resid = (mca["lhs_seed"] - mca["rhs_seed"])[:, :, 1:]
n_seed_mc = mc_resid.shape[0]

def _max_abs_z_mc(r):
    sem = r.std(axis=0, ddof=1) / np.sqrt(n_seed_mc)
    return float(np.max(np.abs(r.mean(axis=0) / sem)))

obs_max_z_mc = _max_abs_z_mc(mc_resid)
rng_perm_mc = np.random.default_rng(0)
null_max_mc = np.empty(20000)
for i in range(20000):
    signs = rng_perm_mc.choice([-1.0, 1.0], size=n_seed_mc)
    null_max_mc[i] = _max_abs_z_mc(mc_resid * signs[:, None, None])
add("NumMlpClosureMaxZPermP", fx(float(np.mean(null_max_mc >= obs_max_z_mc)), 2))
add("NumMlpClosureMaxZPermNinetyFive", fx(float(np.percentile(null_max_mc, 95)), 2))
mc_gap = mca["lhs_seed"] - mca["noe_seed"]
mc_gap_z = np.abs(mc_gap.mean(axis=0)[:, -1] / (mc_gap.std(axis=0, ddof=1)[:, -1] / np.sqrt(n_seed_mc)))
mc_gap_rel = np.abs(mc_gap.mean(axis=0)[:, -1]) / np.abs(mca["lhs_seed"].mean(axis=0)[:, -1])
add("NumMlpClosureConservedZEarly", fx(float(mc_gap_z[0]), 1))
add("NumMlpClosureConservedZLate", fx(float(mc_gap_z[-1]), 2))
crn_all = mca["crn_max_rel"].ravel()
add("NumMlpClosureCrnMedian", sci(float(np.median(crn_all)), 1))
add("NumMlpClosureCrnClean", str(int((crn_all < 1e-8).sum())))
add("NumMlpClosureCrnTotal", str(int(crn_all.size)))
add("NumMlpClosureConservedGapEarly", pct(float(mc_gap_rel[0]), 2))
add("NumMlpClosureEarlyKick", str(int(mc["kick_steps"][0])))
add("NumMlpClosureLateKick", str(int(mc["kick_steps"][-1])))

# ---------------- Fashion-MNIST loss/depth variants ----------------
ce = json.load(open(DATA / "realdata/bridge_ce/meta.json"))
add("NumFashionCeRelCum", pct(ce["cumulative_rel_rmse_total"], 1))
add("NumFashionCeCorrCum", fx(ce["cumulative_corr_total"], 3))
add("NumFashionCeRelCumDiff", pct(ce["cumulative_rel_rmse_diffusion"], 0))
add("NumFashionCeShortfall", fx(ce["diffusion_shortfall"], 2))
add("NumFashionCeRelCumDiffPct", pct(ce["cumulative_rel_rmse_diffusion"], 0))
add("NumFashionCeSeedFullWins", str(int(ce["seed_full_wins"])))
add("NumFashionCeEnsemble", str(int(ce["ensemble_kept"])))
add("NumFashionCeRmseRatioMedian", fx(ce["seed_rmse_ratio_median"], 2))
add("NumFashionCeFinalLoss", fx(ce["final_loss_mean"], 2))

dp = json.load(open(DATA / "realdata/bridge_depth3/meta.json"))
add("NumDepthEnsemble", str(int(dp["ensemble_kept"])))
add("NumDepthHiddenOne", str(int(dp["hidden1"])))
add("NumDepthHiddenTwo", str(int(dp["hidden2"])))
for ch, tag in (("c1", "One"), ("c2", "Two")):
    add(f"NumDepthC{tag}RelCum", pct(dp[f"{ch}_cumulative_rel_rmse_total"], 1))
    add(f"NumDepthC{tag}Corr", fx(dp[f"{ch}_cumulative_corr_total"], 3))
    add(f"NumDepthC{tag}Shortfall", fx(dp[f"{ch}_diffusion_shortfall"], 1))
    add(f"NumDepthC{tag}Wins", str(int(dp[f"{ch}_seed_full_wins"])))
    add(f"NumDepthC{tag}RmseRatio", fx(dp[f"{ch}_seed_rmse_ratio_median"], 2))

# ---------------- DWC-F beta sensitivity ----------------
bs = pd.read_csv(DATA / "defect_control/beta_sensitivity.csv")
bs_pos = bs[bs["beta"] > 0.0]
add("NumBetaAucMin", fx(float(bs_pos["auc_ratio"].min()), 3))
add("NumBetaAucMax", fx(float(bs_pos["auc_ratio"].max()), 3))
add("NumBetaAucZero", fx(float(bs[bs["beta"] == 0.0]["auc_ratio"].iloc[0]), 3))
add("NumBetaGridMin", f"{bs_pos['beta'].min():g}")
add("NumBetaGridMax", f"{bs_pos['beta'].max():g}")

# ---------------- nonlinear MLP width-sensitivity (hidden width 64) ----------------
bmw = json.load(open(DATA / "nonlinear_mlp/bridge_w64/meta.json"))
add("NumMlpWideHidden", str(int(bmw["hidden"])))
add("NumMlpWideRelCum", pct(bmw["cumulative_rel_rmse_total"], 1))
add("NumMlpWideCorrCum", fx(bmw["cumulative_corr_total"], 4))
add("NumMlpWideDiffShortfall", fx(bmw["diffusion_shortfall"], 1))
csw = pd.read_csv(DATA / "nonlinear_mlp/control_w64/summary_metrics.csv").set_index("method")
add("NumMlpWideRwbcAuc", fx(csw.loc["rwbc", "paired_auc_abs_excursion_ratio_vs_sgd"], 3))
add("NumMlpWideDwcFAuc", fx(csw.loc["dwc_f", "paired_auc_abs_excursion_ratio_vs_sgd"], 3))

# ---------------- Fashion-MNIST real-data validation ----------------
fm = json.load(open(DATA / "realdata/bridge/meta.json"))
add("NumFashionEnsemble", str(int(fm["ensemble_kept"])))
add("NumFashionTrainSize", str(int(fm["train_size"])))
add("NumFashionHidden", str(int(fm["hidden"])))
add("NumFashionSteps", str(int(fm["steps"])))
add("NumFashionBatch", str(int(fm["batch_size"])))
add("NumFashionLr", f"{fm['lr']:g}")
add("NumFashionCumObs", sci(fm["cumulative_obs"], 1))
add("NumFashionCumPred", sci(fm["cumulative_pred"], 1))
add("NumFashionCumDiff", sci(fm["cumulative_noise"], 1))
add("NumFashionRelCum", pct(fm["cumulative_rel_rmse_total"], 1))
add("NumFashionRelCumDiff", pct(fm["cumulative_rel_rmse_diffusion"], 0))
add("NumFashionCorrCum", fx(fm["cumulative_corr_total"], 3))
add("NumFashionFinalLoss", fx(fm["final_loss_mean"], 2))
add("NumFashionSeedFullWins", str(int(fm["seed_full_wins"])))
add("NumFashionSeedRmseRatioMedian", fx(fm["seed_rmse_ratio_median"], 2))
# Cancellation structure of the drift on this benchmark: the diffusion-level
# noise term and the squared-gradient correction nearly cancel.  The honest
# ensemble-level statement is sign-and-resolution based: the diffusion-only
# prediction is statistically resolved away from zero while the observed net
# drift is consistent with zero, so the two endpoint t statistics are reported
# instead of a ratio of a resolved number to an unresolved one.
fs = pd.read_csv(DATA / "realdata/bridge/series.csv")
fash_cum_noise = float(fs["cumulative_noise_term"].iloc[-1])
fash_cum_grad = float(fs["cumulative_predicted_total"].iloc[-1] - fs["cumulative_noise_term"].iloc[-1])
add("NumFashionNoiseCum", fx(fash_cum_noise, 3))
add("NumFashionGradCum", fx(fash_cum_grad, 3))
fa = np.load(DATA / "realdata/bridge/arrays.npz")
fash_keep = ~fa["diverged"]
fash_obs_end = fa["all_drift"][fash_keep].cumsum(axis=1)[:, -1]
fash_noise_end = fa["all_noise"][fash_keep].cumsum(axis=1)[:, -1]
n_fash = fash_obs_end.shape[0]
add("NumFashionObsEndT", fx(abs(float(fash_obs_end.mean() / (fash_obs_end.std(ddof=1) / np.sqrt(n_fash)))), 1))
add("NumFashionNoiseEndT", fx(abs(float(fash_noise_end.mean() / (fash_noise_end.std(ddof=1) / np.sqrt(n_fash)))), 1))
# Paired endpoint mismatch obs - noise-only: a presence-of-evidence statistic
# (the two predictions differ with the observed sign, resolved per seed) that
# does not rely on the observed endpoint being unresolved.
fash_paired = fash_obs_end - fash_noise_end
fash_paired_sem = float(fash_paired.std(ddof=1) / np.sqrt(n_fash))
add("NumFashionPairedT", fx(abs(float(fash_paired.mean() / fash_paired_sem)), 0))
add("NumFashionPairedSameSign", str(int((np.sign(fash_paired) == np.sign(fash_paired.mean())).sum())))

fc = pd.read_csv(DATA / "realdata/control/summary_metrics.csv").set_index("method")
add("NumFashionRwbcAuc", fx(fc.loc["rwbc", "paired_auc_abs_excursion_ratio_vs_sgd"], 2))
add("NumFashionDwcFAuc", fx(fc.loc["dwc_f", "paired_auc_abs_excursion_ratio_vs_sgd"], 3))
add("NumFashionRwbcLossGap", sci(fc.loc["rwbc", "paired_final_loss_gap_vs_sgd"], 1))
add("NumFashionDwcFLossGap", sci(fc.loc["dwc_f", "paired_final_loss_gap_vs_sgd"], 1))
add("NumFashionRwbcTestAccGap", sci(fc.loc["rwbc", "paired_final_test_acc_gap_vs_sgd"], 1))
add("NumFashionDwcFTestAccGap", sci(fc.loc["dwc_f", "paired_final_test_acc_gap_vs_sgd"], 1))
fcm = json.load(open(DATA / "realdata/control/meta.json"))
add("NumFashionControlEnsemble", str(int(fcm["ensemble"])))
fsm = pd.read_csv(DATA / "realdata/control/seed_metrics.csv")
fbase = fsm[fsm.method == "sgd"].set_index("seed")["auc_abs_excursion"]
fr = fsm[fsm.method == "rwbc"].set_index("seed")["auc_abs_excursion"] / fbase
fdw = fsm[fsm.method == "dwc_f"].set_index("seed")["auc_abs_excursion"] / fbase
add("NumFashionRwbcWorseSeeds", str(int((fr > 1.0).sum())))
add("NumFashionDwcFBetterSeeds", str(int((fdw < 1.0).sum())))

# Wilson 95% binomial CIs for the paired-count claims (reviewer M4).
n_fc = int(fcm["ensemble"])
add("NumFashionDwcFBetterCI", wilson(int((fdw < 1.0).sum()), n_fc))
add("NumFashionRwbcWorseCI", wilson(int((fr > 1.0).sum()), n_fc))
add("NumFashionSeedFullWinsCI", wilson(int(fm["seed_full_wins"]), int(fm["ensemble_kept"])))
add("NumBridgeSeedFullWinsCI", wilson(int(np.sum(rmse_full_seed < rmse_diff_seed)), int(n_seed)))

# ---------------- Fashion-MNIST without-replacement epoch-shuffle bridge ----------------
# Robustness check: the per-batch identity is per-realization and does not
# depend on how batches are sampled, so it must also track under
# without-replacement epoch-shuffled batches (the standard training regime),
# not just i.i.d. with-replacement mini-batches.
sh = json.load(open(DATA / "realdata/bridge_noshuffle/meta.json"))
add("NumShuffleEnsemble", str(int(sh["ensemble_kept"])))
add("NumShuffleCumObs", sci(sh["cumulative_obs"], 1))
add("NumShuffleCumPred", sci(sh["cumulative_pred"], 1))
add("NumShuffleCumDiff", sci(sh["cumulative_noise"], 1))
add("NumShuffleRelCum", pct(sh["cumulative_rel_rmse_total"], 1))
add("NumShuffleRelCumDiff", pct(sh["cumulative_rel_rmse_diffusion"], 0))
add("NumShuffleCorrCum", fx(sh["cumulative_corr_total"], 3))
add("NumShuffleSeedFullWins", str(int(sh["seed_full_wins"])))
add("NumShuffleSeedFullWinsCI", wilson(int(sh["seed_full_wins"]), int(sh["ensemble_kept"])))
add("NumShuffleSeedRmseRatioMedian", fx(sh["seed_rmse_ratio_median"], 2))
add("NumShuffleFinalLoss", fx(sh["final_loss_mean"], 2))
# Direct comparison to the with-replacement bridge lane's relative accuracy.
add("NumShuffleRelCumDiffFromReplacement", fx(sh["cumulative_rel_rmse_total"] - fm["cumulative_rel_rmse_total"], 3))

# ---------------- Fashion-MNIST multi-output response closure (P1-1) ----------------
# Direct port of the multi-step response-closure protocol to the multi-output
# f(x)=V ReLU(Wx) Fashion-MNIST benchmark, with the readout promoted from a
# vector to the matrix V and generator X(W,V)=(W,-V).
fcc = json.load(open(DATA / "realdata/response_closure/meta.json"))
fcs = pd.read_csv(DATA / "realdata/response_closure/series.csv")
fca = np.load(DATA / "realdata/response_closure/arrays.npz")
add("NumFashionClosureEnsemble", str(int(fcc["ensemble"])))
add("NumFashionClosureMaxLag", str(int(fcc["max_lag"])))
add("NumFashionClosureKicks", ", ".join(str(int(k)) for k in fcc["kick_steps"]))
add("NumFashionClosureEarlyKick", str(int(fcc["kick_steps"][0])))
add("NumFashionClosureMidKick", str(int(fcc["kick_steps"][1])))
add("NumFashionClosureLateKick", str(int(fcc["kick_steps"][-1])))
add("NumFashionClosureMaxAbsZ", fx(fcc["max_abs_z_closure_positive_lag"], 2))

fc_resid = (fca["lhs_seed"] - fca["rhs_seed"])[:, :, 1:]
n_seed_fc = fc_resid.shape[0]


def _max_abs_z_fc(r):
    sem = r.std(axis=0, ddof=1) / np.sqrt(n_seed_fc)
    return float(np.max(np.abs(r.mean(axis=0) / sem)))


obs_max_z_fc = _max_abs_z_fc(fc_resid)
rng_perm_fc = np.random.default_rng(0)
null_max_fc = np.empty(20000)
for i in range(20000):
    signs = rng_perm_fc.choice([-1.0, 1.0], size=n_seed_fc)
    null_max_fc[i] = _max_abs_z_fc(fc_resid * signs[:, None, None])
add("NumFashionClosureMaxZPermP", fx(float(np.mean(null_max_fc >= obs_max_z_fc)), 2))
add("NumFashionClosureMaxZPermNinetyFive", fx(float(np.percentile(null_max_fc, 95)), 2))

fc_final_lag = fcs["lag"].max()
fc_gap_digits = {"Early": 2, "Late": 3}
for tag, kick_idx in (("Early", 0), ("Mid", 1), ("Late", -1)):
    kstep = int(fcc["kick_steps"][kick_idx])
    row = fcs[(fcs["kick_step"] == kstep) & (fcs["lag"] == fc_final_lag)].iloc[0]
    add(f"NumFashionClosureConservedZ{tag}", fx(abs(row["z_conserved_gap"]), 2 if tag == "Mid" else 1))
    if tag in fc_gap_digits:
        gap_rel = abs(row["defect_accumulation"]) / abs(row["measured_response"])
        add(f"NumFashionClosureConservedGap{tag}", pct(gap_rel, fc_gap_digits[tag]))

crn_fc = fca["crn_max_rel"].ravel()
add("NumFashionClosureCrnMedian", sci(float(np.median(crn_fc)), 1))
add("NumFashionClosureCrnResid", sci(float(crn_fc.max()), 1))
add("NumFashionClosureCrnClean", str(int((crn_fc < 1e-8).sum())))
add("NumFashionClosureCrnTotal", str(int(crn_fc.size)))

# ---------------- downstream utility of DWC-F under weight decay (P1-2) ----------------
# Paired protocol: does controlling the rescaling channel C=(||a||^2-||b||^2)/2
# stabilize the downstream effective-LR and log-norm-ratio proxies under weight
# decay, and at what final-loss cost?
dwu_ps = pd.read_csv(DATA / "scale_geometry/downstream_utility/paired_summary.csv")
dwu_ar = pd.read_csv(DATA / "scale_geometry/downstream_utility/alpha_robustness.csv")
dwu_em = pd.read_csv(DATA / "scale_geometry/downstream_utility/exactmap_check.csv")
dwu_meta = json.load(open(DATA / "scale_geometry/downstream_utility/protocol_manifest.json"))
add("NumDwuEnsemble", str(int(dwu_meta["ensemble"])))

dwu_wds = sorted(dwu_ps["weight_decay"].unique())
dwu_tags = {dwu_wds[0]: "Low", dwu_wds[1]: "Mid", dwu_wds[2]: "High"}
dwu_max_p = 0.0
for wd, tag in dwu_tags.items():
    sub = dwu_ps[dwu_ps["weight_decay"] == wd].set_index("metric")
    eff, logr, loss = sub.loc["tail_eff_lr_std"], sub.loc["tail_log_ratio_std"], sub.loc["final_loss"]
    add(f"NumDwuEffLrRed{tag}", pct(1.0 - eff["mean_ratio_dwcf_over_sgd"], 1))
    add(f"NumDwuLogRatioRed{tag}", pct(1.0 - logr["mean_ratio_dwcf_over_sgd"], 1))
    add(f"NumDwuLossInc{tag}", pct(loss["mean_ratio_dwcf_over_sgd"] - 1.0, 1))
    add(f"NumDwuLossGapAbs{tag}", sci(float(loss["mean_dwc_f"] - loss["mean_sgd_wd"]), 1))
    add(f"NumDwuLossBase{tag}", sci(float(loss["mean_sgd_wd"]), 2))
    add(f"NumDwuFracLower{tag}", fx(float(eff["frac_seeds_dwcf_lower"]), 2))
    dwu_max_p = max(dwu_max_p, eff["sign_test_p"], eff["wilcoxon_p"], logr["sign_test_p"],
                     logr["wilcoxon_p"], loss["sign_test_p"], loss["wilcoxon_p"])
add("NumDwuMaxP", sci(float(dwu_max_p), 1))

dwu_alpha_wd = dwu_wds[-1]  # alpha sweep is reported at the strongest weight decay
dwu_alphas = sorted(dwu_ar["alpha"].unique())
dwu_alpha_tags = {dwu_alphas[0]: "Low", dwu_alphas[1]: "Primary", dwu_alphas[-1]: "High"}
dwu_loss_base_max = float(dwu_ps[(dwu_ps["weight_decay"] == dwu_alpha_wd)
                                  & (dwu_ps["metric"] == "final_loss")]["mean_sgd_wd"].iloc[0])
for a, tag in dwu_alpha_tags.items():
    row = dwu_ar[(dwu_ar["alpha"] == a) & (dwu_ar["weight_decay"] == dwu_alpha_wd)].iloc[0]
    add(f"NumDwuAlpha{tag}EffLr", fx(float(row["mean_ratio_tail_eff_lr_std"]), 3))
    add(f"NumDwuAlpha{tag}LogRatio", fx(float(row["mean_ratio_tail_log_ratio_std"]), 3))
    add(f"NumDwuAlpha{tag}LossIncPct", pct(float(row["mean_final_loss_gap"]) / dwu_loss_base_max, 1))

dwu_exact_diff = []
for wd in dwu_wds:
    sub = dwu_em[dwu_em["weight_decay"] == wd]
    gap_add = (sub["dwcf_additive_final_loss"] - sub["sgd_wd_final_loss"]).mean()
    gap_exact = (sub["dwcf_exact_final_loss"] - sub["sgd_wd_final_loss"]).mean()
    dwu_exact_diff.append(abs(gap_add - gap_exact))
add("NumDwuExactMapMaxDiff", sci(float(max(dwu_exact_diff)), 1))
add("NumDwuExactMapDiverged", str(int(dwu_em["dwcf_exact_diverged"].sum())))
add("NumDwuExactMapRuns", str(int(len(dwu_em))))

# ---------------- CIFAR-10 absolute operating point ----------------
# Absolute accuracy/loss of the SGD baseline (the control-ablation lanes only
# report paired gaps against SGD; this gives the operating point itself).
cifar_sgd = pd.read_csv(DATA / "cifar_convnet/control/seed_metrics.csv")
cifar_sgd = cifar_sgd[cifar_sgd["method"] == "sgd"]
add("NumCifarTestAcc", pct(float(cifar_sgd["final_test_acc"].mean()), 1))
add("NumCifarTrainLoss", fx(float(cifar_sgd["final_train_loss"].mean()), 3))
add("NumCifarTestLoss", fx(float(cifar_sgd["final_test_loss"].mean()), 3))
add("NumCifarBaselineSeeds", str(int(len(cifar_sgd))))

# ---------------- regime predictability from initialization ----------------
# Is "which regime a config lands in is not predictable a priori" an
# in-principle limitation or merely an observed one? Classify each of the 11
# genericity-grid configurations' regime from its INITIAL state (step 0,
# before any SGD update) with the same near-balance/dominance rule used for
# the observed final regime, and compare.
gi = pd.read_csv(DATA / "realdata/genericity_init/grid_init.csv")
gim = json.load(open(DATA / "realdata/genericity_init/meta.json"))
add("NumRegimeInitConfigs", str(int(gim["n_configs"])))
add("NumRegimeInitCorrect", str(int(gim["n_correct"])))
add("NumRegimeInitCorrectCI", wilson(int(gim["n_correct"]), int(gim["n_configs"])))
add("NumRegimeInitEnsemble", str(int(gi["ensemble"].iloc[0])))

# ---------------- batch-size sweep (Fashion-MNIST bridge lane) ----------------
_bs_list = [16, 32, 64, 128, 256]
_bs_noise, _bs_pred, _bs_wins = [], [], []
for _S in _bs_list:
    _m = json.load(open(DATA / f"realdata/bridge_bs{_S}/meta.json"))
    _bs_noise.append(float(_m["cumulative_noise"]))
    _bs_pred.append(float(_m["cumulative_pred"]))
    _bs_wins.append(int(_m["seed_full_wins"]))
add("NumBsMin", str(min(_bs_list)))
add("NumBsMax", str(max(_bs_list)))
add("NumBsCount", str(len(_bs_list)))
add("NumBsEnsemble", str(int(json.load(open(DATA / "realdata/bridge_bs64/meta.json"))["ensemble"])))
add("NumBsNoiseMin", sci(min(_bs_noise), 1))
add("NumBsNoiseMax", sci(max(_bs_noise), 1))
add("NumBsNoiseSpan", fx(max(_bs_noise) / min(_bs_noise), 0))
_bs_grad = [p - n for n, p in zip(_bs_noise, _bs_pred)]
add("NumBsGradSpan", fx(max(abs(g) for g in _bs_grad) / min(abs(g) for g in _bs_grad), 1))
add("NumBsSlope", fx(float(np.polyfit(np.log(_bs_list), np.log(np.abs(_bs_noise)), 1)[0]), 2))
add("NumBsWinsMin", str(min(_bs_wins)))
add("NumBsWinsMax", str(max(_bs_wins)))
# sign change of the predicted net drift, and the interpolated crossing in S
_i = next(k for k in range(len(_bs_list) - 1) if (_bs_pred[k] > 0) != (_bs_pred[k + 1] > 0))
_tt = _bs_pred[_i] / (_bs_pred[_i] - _bs_pred[_i + 1])
add("NumBsCrossS", str(int(round(float(np.exp(np.log(_bs_list[_i]) + _tt * (np.log(_bs_list[_i + 1]) - np.log(_bs_list[_i])))))))
    )
add("NumBsPredSmall", sci(_bs_pred[0], 1))
add("NumBsPredLarge", sci(_bs_pred[-1], 1))
add("NumBsShippedS", str(int(json.load(open(DATA / "realdata/bridge/meta.json"))["batch_size"])))

# ---------------- exactness lane (quartic Noether potential) ----------------
ost = pd.read_csv(DATA / "theorem_checks/exactness/onestep_summary.csv").sort_values("eta")
add("NumExactBeta", f"{json.load(open(DATA / 'theorem_checks/exactness/meta.json'))['beta']:g}")
add("NumExactOneStepSeeds", str(int(ost["ensemble"].iloc[0])))
add("NumExactProbes", sci(float(ost["n_probes"].iloc[0]), 0))
add("NumExactEtaMin", f"{ost['eta'].min():g}")
add("NumExactEtaMax", f"{ost['eta'].max():g}")
add("NumExactZSecondMax", fx(float(ost["combined_z_second"].abs().max()), 0))
resolved = ost[ost["combined_z_second"].abs() > 2.0]
add("NumExactEtaResolved", f"{resolved['eta'].min():g}" if len(resolved) else "--")
add("NumExactZExactMaxAbs", fx(float(ost["combined_z_exact"].abs().max()), 2))
ratio = (ost["mean_gap_measured"] / ost["mean_gap_pred"])[ost["combined_z_second"].abs() > 2.0]
add("NumExactGapRatioMin", fx(float(ratio.min()), 2))
add("NumExactGapRatioMax", fx(float(ratio.max()), 2))
tr = pd.read_csv(DATA / "theorem_checks/exactness/summary.csv")
add("NumExactTrajSeeds", str(int(tr["ensemble"].iloc[0])))
add("NumExactTrajEta", f"{tr['eta'].iloc[0]:g}")
tr_obs, tr_noise = float(tr["cum_obs_end"].iloc[0]), float(tr["cum_noise_end"].iloc[0])
tr_sec, tr_ex = float(tr["cum_second_end"].iloc[0]), float(tr["cum_exact_end"].iloc[0])
add("NumExactTrajNoiseShort", pct(abs(tr_noise - tr_obs) / abs(tr_obs), 0))
add("NumExactTrajSecGapRel", sci(abs(tr_ex - tr_sec) / abs(tr_sec), 0))
add("NumExactIdentResidMax", sci(float(tr["ident_resid_max"].max()), 1))

# ---------------- Fashion genericity sweep ----------------
gg = pd.read_csv(DATA / "realdata/genericity/grid.csv")
add("NumGenericityConfigs", str(len(gg)))
add("NumGenericityEnsemble", str(int(gg["ensemble"].iloc[0])))
base_g = gg[(gg.lr == 0.05) & (gg.hidden == 128) & (gg.init_scale == 0.05)].iloc[0]
add("NumGenericityKappaBase", fx(float(base_g["cancellation_index"]), 2))
hi_eta = gg[(gg.lr == 0.10) & (gg.hidden == 128) & (gg.init_scale == 0.05)].iloc[0]
add("NumGenericityKappaHiEta", fx(float(hi_eta["cancellation_index"]), 2))
add("NumGenericityBalanced", str(int((gg["cancellation_index"] < 0.3).sum())))
GEN_TABLE = ROOT / "tables" / "genericity_table_rows.tex"
gen_rows = []
for _, r in gg.sort_values(["lr", "hidden", "init_scale"]).iterrows():
    regime = ("near balance" if r.cancellation_index < 0.3
              else ("noise dominated" if abs(r.cum_noise_mean) > 3 * abs(r.cum_grad_mean)
                    else ("gradient dominated" if abs(r.cum_grad_mean) > 3 * abs(r.cum_noise_mean)
                          else "mixed")))
    gen_rows.append(
        f"${r.lr:g}$ & ${int(r.hidden)}$ & ${r.init_scale:g}$ & ${r.cum_noise_mean:.3f}$ & "
        f"${r.cum_grad_mean:.3f}$ & ${r.cancellation_index:.2f}$ & ${r.cum_obs_t:.1f}$ & {regime} \\\\")
GEN_TABLE.write_text("\n".join(gen_rows) + "\n", encoding="utf-8")

# ---------------- rWBC score-estimation ablation ----------------
abl = pd.read_csv(DATA / "realdata/control_ablation/summary_metrics.csv").set_index("method")
add("NumFashionRwbcOracleAuc", fx(abl.loc["rwbc_oracle", "paired_auc_abs_excursion_ratio_vs_sgd"], 2))
add("NumFashionRwbcNoEmaAuc", fx(abl.loc["rwbc_noema", "paired_auc_abs_excursion_ratio_vs_sgd"], 2))
add("NumFashionRwbcAblWorse", str(int(abl.loc["rwbc_oracle", "worse_than_sgd_seeds"])))
add("NumFashionRwbcAblEnsemble", str(int(abl.loc["rwbc_oracle", "ensemble"])))

# ---------------- permutation calibration of conserved-reference rejections ----------------
def _perm_p_conserved(arr_path: str) -> str:
    arr = np.load(DATA / arr_path)
    gap = (arr["lhs_seed"] - arr["noe_seed"])[:, :, 1:]
    n_s = gap.shape[0]
    def mz(r):
        sem = r.std(axis=0, ddof=1) / np.sqrt(n_s)
        return float(np.max(np.abs(r.mean(axis=0) / sem)))
    obs = mz(gap)
    rng_c = np.random.default_rng(1)
    count = 0
    n_perm = 20000
    for _ in range(n_perm):
        signs = rng_c.choice([-1.0, 1.0], size=n_s)
        if mz(gap * signs[:, None, None]) >= obs:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return f"<10^{{-4}}" if count == 0 else fx(p, 4)

add("NumClosureConservedPermP", _perm_p_conserved("theorem_checks/response_closure/arrays.npz"))
add("NumMlpClosureConservedPermP", _perm_p_conserved("nonlinear_mlp/response_closure/arrays.npz"))
add("NumFashionClosureConservedPermP", _perm_p_conserved("realdata/response_closure/arrays.npz"))

# ---------------- Fashion endpoint resolution / power ----------------
fash_obs_sem = float(fash_obs_end.std(ddof=1) / np.sqrt(n_fash))
add("NumFashionObsEndSem", sci(fash_obs_sem, 1))
add("NumFashionMinDetect", sci(2.0 * fash_obs_sem, 1))
fash_pred_end = (fa["all_pred"][fash_keep]).cumsum(axis=1)[:, -1]
add("NumFashionPredEndSem", sci(float(fash_pred_end.std(ddof=1) / np.sqrt(n_fash)), 1))

# ---------------- CIFAR-10 convolutional validation ----------------
cf = json.load(open(DATA / "cifar_convnet/bridge/meta.json"))
add("NumCifarEnsemble", str(int(cf["ensemble_kept"])))
add("NumCifarTrainSize", str(int(cf["train_size"])))
add("NumCifarSteps", str(int(cf["steps"])))
add("NumCifarBatch", str(int(cf["batch_size"])))
add("NumCifarLr", f"{cf['lr']:g}")
add("NumCifarChanOne", str(int(cf["c1"])))
add("NumCifarChanTwo", str(int(cf["c2"])))
add("NumCifarFinalLoss", fx(cf["final_loss_mean"], 2))
add("NumCifarIdentityResid", sci(cf["identity_resid_max"], 1))
for ch, tag in (("c1", "One"), ("c2", "Two")):
    add(f"NumCifarC{tag}RelCum", pct(cf[f"{ch}_cumulative_rel_rmse_total"], 1))
    add(f"NumCifarC{tag}RelCumDiff", pct(cf[f"{ch}_cumulative_rel_rmse_diffusion"], 0))
    add(f"NumCifarC{tag}Corr", fx(cf[f"{ch}_cumulative_corr_total"], 3))
    add(f"NumCifarC{tag}Wins", str(int(cf[f"{ch}_seed_full_wins"])))
    add(f"NumCifarC{tag}RmseRatio", fx(cf[f"{ch}_seed_rmse_ratio_median"], 2))
    add(f"NumCifarC{tag}Obs", sci(cf[f"{ch}_cumulative_obs"], 1))
    add(f"NumCifarC{tag}Pred", sci(cf[f"{ch}_cumulative_pred"], 1))
    add(f"NumCifarC{tag}Noise", sci(cf[f"{ch}_cumulative_noise"], 1))
    add(f"NumCifarC{tag}ObsEndT", fx(abs(cf[f"{ch}_obs_end_t"]), 1))
    add(f"NumCifarC{tag}NoiseEndT", fx(abs(cf[f"{ch}_noise_end_t"]), 1))
add("NumCifarCOneWinsCI", wilson(int(cf["c1_seed_full_wins"]), int(cf["ensemble_kept"])))

cfc = pd.read_csv(DATA / "cifar_convnet/control/summary_metrics.csv").set_index("method")
cfm = json.load(open(DATA / "cifar_convnet/control/meta.json"))
add("NumCifarControlEnsemble", str(int(cfm["ensemble"])))
add("NumCifarRwbcAuc", fx(cfc.loc["rwbc", "paired_auc_abs_excursion_ratio_vs_sgd"], 2))
add("NumCifarDwcFAuc", fx(cfc.loc["dwc_f", "paired_auc_abs_excursion_ratio_vs_sgd"], 3))
add("NumCifarRwbcLossGap", sci(cfc.loc["rwbc", "paired_final_loss_gap_vs_sgd"], 1))
add("NumCifarDwcFLossGap", sci(cfc.loc["dwc_f", "paired_final_loss_gap_vs_sgd"], 1))
add("NumCifarDwcFTestAccGap", sci(cfc.loc["dwc_f", "paired_final_test_acc_gap_vs_sgd"], 1))
add("NumCifarRwbcWorseSeeds", str(int(cfc.loc["rwbc", "worse_than_sgd_seeds"])))
add("NumCifarRwbcBetterSeeds", str(int(cfc.loc["rwbc", "better_than_sgd_seeds"])))
add("NumCifarDwcFBetterSeeds", str(int(cfc.loc["dwc_f", "better_than_sgd_seeds"])))
add("NumCifarDwcFBetterCI", wilson(int(cfc.loc["dwc_f", "better_than_sgd_seeds"]), int(cfm["ensemble"])))

# ---------------- source-dependent MSRJD Ward current (P1-3) ----------------
# Two-time current-potential correlator <Q_X(k)C(theta_tau)>, measured via the
# force-response dictionary (update-force perturbation, not a state
# displacement): force-response (stream A) vs. analytic adjoint (stream B) on
# disjoint randomness, against the conserved (unbroken-symmetry) reference.
src_summary = json.load(open(DATA / "theorem_checks/source_response/summary.json"))
src_profile = pd.read_csv(DATA / "theorem_checks/source_response/current_profile.csv")
add("NumSrcEnsemble", str(int(src_summary["config"]["ensemble"])))
add("NumSrcProbes", str(int(src_summary["config"]["probes"])))
add("NumSrcKick", str(int(src_summary["config"]["k0"])))
add("NumSrcTaus", "; ".join(str(int(t)) for t in src_summary["config"]["taus"]))

src_tau_tags = {40: "Forty", 60: "Sixty"}
for tau in src_summary["config"]["taus"]:
    tag = src_tau_tags[int(tau)]
    pt = src_summary["per_tau"][str(tau)]
    add(f"NumSrcContactTau{tag}", fx(pt["contact"], 3))
    add(f"NumSrcAccZTau{tag}", fx(abs(pt["z_acc_lhs_minus_rhs"]), 2))
    add(f"NumSrcConservedZTau{tag}", fx(pt["max_abs_z_conserved"], 2))
    sub = src_profile[src_profile["tau"] == tau]
    add(f"NumSrcGapTau{tag}", fx(float(sub["conserved_gap"].abs().max()), 4))

src_taus = src_summary["config"]["taus"]
add("NumSrcCrnResid", sci(max(src_summary["per_tau"][str(t)]["crn_max_rel"] for t in src_taus), 1))
add("NumSrcClosureZ", fx(max(src_summary["per_tau"][str(t)]["max_abs_z_closure"] for t in src_taus), 2))
add("NumSrcConservedZ", fx(max(src_summary["per_tau"][str(t)]["max_abs_z_conserved"] for t in src_taus), 2))
src_rel_gap = pd.concat([
    (src_profile[src_profile["tau"] == t]["conserved_gap"].abs()
     / abs(src_summary["per_tau"][str(t)]["contact"]))
    for t in src_taus
])
add("NumSrcMaxRelGap", pct(float(src_rel_gap.max()), 2))

# Increment reconstruction: the exact discrete identity G(k)-G(k-1) =
# -nabla C^T M D_X (the source-step defect insertion), checked per realization
# against the adjoint-stream current differences.
src_recon_resid = []
for tau in src_taus:
    arr = np.load(DATA / f"theorem_checks/source_response/arrays_tau{tau}.npz")
    diff = np.diff(arr["rhs"], axis=1)
    src_recon_resid.append(np.abs(diff - arr["inc_rhs"][:, 1:]).max())
add("NumSrcReconResid", sci(float(max(src_recon_resid)), 1))

# ---------------- generated SM control-table body ----------------
# Every numeric row of the full controller sweep table is generated from
# summary_metrics.csv so the table cannot drift from the shipped data.
TABLE_OUT = ROOT / "tables" / "control_table_rows.tex"
DISPLAY = {"rwbc": "rWBC", "dwc_f": "DWC-F", "dwc_a": "DWC-A", "dwc_o": "DWC-O"}
TABLE_ROWS = [
    ("rwbc", ["0.25", "0.50", "0.75", "1.00"]),
    ("dwc_f", ["0.25", "0.50", "0.75", "1.00"]),
    ("dwc_a", ["0.25", "0.50", "0.75", "1.00"]),
    ("dwc_o", ["0.25", "0.50", "0.75", "1.00"]),
]


def _ratio_cell(x: float) -> str:
    if abs(x) >= 100.0:
        return f"{x:.0f}"
    if abs(x) >= 10.0:
        return f"{x:.1f}"
    return f"{x:.3f}"


def _signed_sci(x: float) -> str:
    sign = "+" if x > 0 else "-"
    return f"{sign}{sci(abs(x), 1)}"


table_lines = ["% Auto-generated by tools/make_numbers.py -- do not edit by hand."]
for family, alphas in TABLE_ROWS:
    for alpha in alphas:
        row = d.loc[f"{family}_a{alpha}"]
        cells = [
            DISPLAY[family],
            f"${alpha}$",
            f"${_ratio_cell(row['paired_auc_abs_excursion_ratio_vs_sgd'])}$",
            f"${_ratio_cell(row['paired_mean_abs_raw_drift_ratio_vs_sgd'])}$",
            f"${_signed_sci(row['paired_final_loss_gap_vs_sgd'])}$",
            f"${row['paired_final_abs_full_score_ratio_vs_sgd']:.3f}$",
        ]
        table_lines.append(" & ".join(cells) + r" \\")
table_text = "\n".join(table_lines) + "\n"
TABLE_OUT.write_text(table_text, encoding="utf-8")

lines = ["% Auto-generated by tools/make_numbers.py -- do not edit by hand."]
for name, value in macros.items():
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
macro_text = "\n".join(lines) + "\n"
OUT.write_text(macro_text, encoding="utf-8")
print(f"wrote {OUT} with {len(macros)} macros")
print(f"wrote {TABLE_OUT} with {len(table_lines) - 1} table rows")
