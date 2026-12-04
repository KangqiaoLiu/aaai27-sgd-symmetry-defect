"""P1-3: genuinely source-dependent path-space measurement.

Measures the MSRJD Ward *current* two-time correlator

    G(k, tau) = < Q_X(k) C(theta_tau) >,   Q_{X,k+1/2} = hat_theta_k^T X(theta_{k+1}),

on the linear two-block benchmark, and tests the non-contact part of the mixed
insertion identity (main.tex eq:main-mixed-noether-identity)

    d/dt < Q_X(t) C(theta_tau) > = - < b_X^diff(t) C(theta_tau) >     (t != tau).

Q_X carries the response field hat_theta, which is NOT a trajectory quantity: via
the MSRJD force-response dictionary an insertion of hat_theta_k equals minus the
linear response to a force added to the SGD update at step k,
    < hat_theta_{k,a} O > = - d<O>/d h_{k,a}.
Freezing v = X(theta_{k+1}) and adding +-eps*v to the update at step k, then
propagating to tau, gives, per realization,

    G(k, tau) = - nabla C(theta_tau)^T M_{tau,k+1} X(theta_{k+1}),   M = prod DF,

with the Ito equal-time contraction automatically absent (theta_{<=k} untouched)
and nabla . X = tr(A) = 0 for rescaling, so the divergence contact drops.

Two structurally different, disjoint-randomness estimators of the SAME G:
  * LHS  (stream A): Richardson central force-response through real SGD reruns.
  * RHS  (stream B): analytic adjoint  - w_{k+1} . X(theta_{k+1}),
                     w propagated by DF^T (= DF action here; Jacobian symmetric).

Exact discrete non-conservation (per realization, telescoping under common
random numbers):
    G(k,tau) - G(k-1,tau) = - nabla C(theta_tau)^T M_{tau,k+1} D_X(theta_k,B_k),
    D_X = X(F_B theta_k) - DF_B(theta_k) X(theta_k)   (one_step_defect).

Unbroken-symmetry reference: D_X == 0  =>  current conserved  =>
    G(k,tau) == G(tau-1,tau) == - < ||X(theta_tau)||^2 >   for all k.
Rejecting that flat reference is the broken-Ward statement, carried by the
response field, that no single-time ordinary observable can produce.

Disjoint seed family (150000..199999); does NOT touch any existing experiment.
Real runs only.  Writes to data/theorem_checks/source_response/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "theorem_checks" / "src"))
from sgd_wti_sec5_figures import benchmarks as B  # noqa: E402


def Xvec(a, b):
    return a.copy(), -b.copy()          # X(theta) = (a, -b)


def gradC(a, b):
    return a.copy(), -b.copy()          # nabla C = (a, -b) = X  (C = (|a|^2-|b|^2)/2)


def _step(a, b, idx, x, y, lr):
    _, _, ga, gb = B.minibatch_two_block_gradients(a, b, x[idx], y[idx])
    return a - lr * ga, b - lr * gb


def continuation(a0, b0, pb, x, y, lr):
    H = pb.shape[0]
    dim = a0.shape[0]
    A = np.zeros((H + 1, dim)); Bb = np.zeros((H + 1, dim))
    A[0], Bb[0] = a0, b0
    for j in range(H):
        A[j + 1], Bb[j + 1] = _step(A[j], Bb[j], pb[j], x, y, lr)
    return A, Bb


def adjoint_current(a0, b0, pb, x, y, lr):
    """G_rec(k,tau) for k = k0..tau-1 on one probe stream (analytic adjoint)."""
    H = pb.shape[0]
    A, Bb = continuation(a0, b0, pb, x, y, lr)
    wa, wb = gradC(A[H], Bb[H])
    G = np.zeros(H)
    for j in range(H - 1, -1, -1):
        xa, xb = Xvec(A[j + 1], Bb[j + 1])
        G[j] = -(wa @ xa + wb @ xb)
        wa, wb = B.sgd_map_jvp(A[j], Bb[j], x[pb[j]], y[pb[j]], lr, wa, wb)
    return G, B.orbit_norm(A[H], Bb[H])


def force_current(a0, b0, pb, x, y, lr, eps):
    """G_meas(k,tau) via Richardson-extrapolated central force-response reruns."""
    H = pb.shape[0]
    A, Bb = continuation(a0, b0, pb, x, y, lr)
    G = np.zeros(H)
    for j in range(H):
        va, vb = Xvec(A[j + 1], Bb[j + 1])

        def prop(sgn, e):
            aa = A[j + 1] + sgn * e * va
            bb = Bb[j + 1] + sgn * e * vb
            for jj in range(j + 1, H):
                aa, bb = _step(aa, bb, pb[jj], x, y, lr)
            return B.noether_potential(aa, bb)

        d1 = (prop(+1, eps) - prop(-1, eps)) / (2.0 * eps)
        d2 = (prop(+1, 0.5 * eps) - prop(-1, 0.5 * eps)) / eps
        G[j] = -(4.0 * d2 - d1) / 3.0
    return G


def defect_increment(a0, b0, pb, x, y, lr):
    """- nabla C(theta_tau)^T M_{tau,k+1} D_X(theta_k,B_k) for k = k0..tau-2 (adjoint)."""
    H = pb.shape[0]
    A, Bb = continuation(a0, b0, pb, x, y, lr)
    wa, wb = gradC(A[H], Bb[H])
    inc = np.full(H, np.nan)
    # push adjoint down to w_{k+1}, then contract with one-step defect D_X(theta_k)
    for j in range(H - 1, -1, -1):
        # w currently = M_{tau,k0+j+1}^T nabla C ; defect at step k0+j uses batch pb[j]
        da, db, _, _ = B.one_step_defect(A[j], Bb[j], x[pb[j]], y[pb[j]], lr)
        inc[j] = -(wa @ da + wb @ db)              # = G(k0+j,tau) - G(k0+j-1,tau)
        wa, wb = B.sgd_map_jvp(A[j], Bb[j], x[pb[j]], y[pb[j]], lr, wa, wb)
    return inc  # inc[j] is the increment landing at k=k0+j (needs k0+j-1 defined)


def run(cfg):
    dim = cfg["dim"]; train_size = cfg["train_size"]; batch_size = cfg["batch_size"]
    lr = cfg["lr"]; init_scale = cfg["init_scale"]; target_scale = cfg["target_scale"]
    k0 = cfg["k0"]; taus = cfg["taus"]; ensemble = cfg["ensemble"]
    P = cfg["probes"]; eps = cfg["eps"]
    target = B.single_target(dim, target_scale)
    Hmax = max(taus) - k0

    out = {}
    for tau in taus:
        H = tau - k0
        ks = np.arange(k0, tau)                      # injection step, current time
        lhs = np.zeros((ensemble, H))                # force current, stream A
        rhs = np.zeros((ensemble, H))                # adjoint current, stream B
        inc_rhs = np.zeros((ensemble, H))            # defect-reconstructed increments, stream B
        nx = np.zeros(ensemble)                      # <||X(theta_tau)||^2>, stream B
        crn_rel = np.zeros(ensemble)                 # per-realization telescoping residual

        for s in range(ensemble):
            x, y = B.fixed_dataset(150000 + s, train_size, dim, target)
            a, b = B.initial_two_block(151000 + s, dim, init_scale)
            warm = np.random.default_rng(152000 + s).integers(0, train_size, size=(k0, batch_size))
            for k in range(k0):
                a, b = _step(a, b, warm[k], x, y, lr)
            a0, b0 = a.copy(), b.copy()

            rA = np.random.default_rng(160000 + 100 * s + tau)
            rB = np.random.default_rng(170000 + 100 * s + tau)
            accL = np.zeros(H); accR = np.zeros(H); accI = np.zeros(H); nn = 0.0
            for _ in range(P):
                pbA = rA.integers(0, train_size, size=(H, batch_size))
                pbB = rB.integers(0, train_size, size=(H, batch_size))
                accL += force_current(a0, b0, pbA, x, y, lr, eps)
                gR, n = adjoint_current(a0, b0, pbB, x, y, lr)
                accR += gR; nn += n
                accI += defect_increment(a0, b0, pbB, x, y, lr)
            lhs[s] = accL / P; rhs[s] = accR / P; inc_rhs[s] = accI / P; nx[s] = nn / P

            # common-random-number telescoping check (one shared stream)
            pbC = np.random.default_rng(180000 + 100 * s + tau).integers(0, train_size, size=(H, batch_size))
            gf = force_current(a0, b0, pbC, x, y, lr, eps)
            ga, _ = adjoint_current(a0, b0, pbC, x, y, lr)
            crn_rel[s] = float(np.max(np.abs(gf - ga) / np.maximum(np.abs(ga), 1e-12)))

        def sem(v):
            return v.std(axis=0, ddof=1) / np.sqrt(v.shape[0])

        resid = lhs - rhs                                    # closure residual (disjoint)
        z_close = resid.mean(0) / np.where(sem(resid) > 0, sem(resid), np.nan)
        gap = lhs - (-nx)[:, None]                            # conserved-reference gap
        z_consv = gap.mean(0) / np.where(sem(gap) > 0, sem(gap), np.nan)
        acc_L = lhs[:, 0] - lhs[:, -1]                        # accumulated non-conservation
        acc_R = rhs[:, 0] - rhs[:, -1]

        out[tau] = dict(
            ks=ks, lhs=lhs, rhs=rhs, inc_rhs=inc_rhs, nx=nx, crn_rel=crn_rel,
            lhs_mean=lhs.mean(0), lhs_sem=sem(lhs), rhs_mean=rhs.mean(0), rhs_sem=sem(rhs),
            resid_mean=resid.mean(0), resid_sem=sem(resid), z_close=z_close,
            gap_mean=gap.mean(0), gap_sem=sem(gap), z_consv=z_consv,
            contact=float(-nx.mean()),
            acc_L=float(acc_L.mean()), acc_L_sem=float(acc_L.std(ddof=1) / np.sqrt(ensemble)),
            acc_R=float(acc_R.mean()), acc_R_sem=float(acc_R.std(ddof=1) / np.sqrt(ensemble)),
            z_acc_L=float(acc_L.mean() / (acc_L.std(ddof=1) / np.sqrt(ensemble))),
            z_acc_R=float(acc_R.mean() / (acc_R.std(ddof=1) / np.sqrt(ensemble))),
            z_acc_LR=float((acc_L - acc_R).mean() / ((acc_L - acc_R).std(ddof=1) / np.sqrt(ensemble) + 1e-30)),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", type=int, default=48)
    ap.add_argument("--probes", type=int, default=40)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = dict(dim=32, train_size=4096, batch_size=64, lr=0.025, init_scale=0.20,
               target_scale=0.75, k0=20, taus=[40, 60], ensemble=args.ensemble,
               probes=args.probes, eps=2.0e-3)
    if args.quick:
        cfg.update(ensemble=8, probes=8, taus=[40])

    t0 = time.time()
    out = run(cfg)
    elapsed = time.time() - t0

    outdir = REPO / "data" / "theorem_checks" / "source_response"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = {"config": cfg, "elapsed_sec": elapsed, "per_tau": {}}
    for tau, d in out.items():
        for i, k in enumerate(d["ks"]):
            rows.append(dict(
                tau=int(tau), k=int(k),
                G_lhs_force=float(d["lhs_mean"][i]), G_lhs_sem=float(d["lhs_sem"][i]),
                G_rhs_adjoint=float(d["rhs_mean"][i]), G_rhs_sem=float(d["rhs_sem"][i]),
                closure_residual=float(d["resid_mean"][i]), closure_residual_sem=float(d["resid_sem"][i]),
                z_closure=float(d["z_close"][i]),
                conserved_gap=float(d["gap_mean"][i]), conserved_gap_sem=float(d["gap_sem"][i]),
                z_conserved=float(d["z_consv"][i]),
                inc_rhs_defect=float(d["inc_rhs"].mean(0)[i]),
            ))
        summary["per_tau"][int(tau)] = dict(
            contact=d["contact"],
            acc_nonconservation_lhs=d["acc_L"], acc_nonconservation_lhs_sem=d["acc_L_sem"],
            acc_nonconservation_rhs=d["acc_R"], acc_nonconservation_rhs_sem=d["acc_R_sem"],
            z_acc_lhs=d["z_acc_L"], z_acc_rhs=d["z_acc_R"], z_acc_lhs_minus_rhs=d["z_acc_LR"],
            max_abs_z_closure=float(np.nanmax(np.abs(d["z_close"]))),
            max_abs_z_conserved=float(np.nanmax(np.abs(d["z_consv"]))),
            max_abs_z_conserved_noncontact=float(np.nanmax(np.abs(d["z_consv"][:-1]))),
            crn_max_rel=float(np.max(d["crn_rel"])),
        )
        np.savez_compressed(outdir / f"arrays_tau{tau}.npz",
                            ks=d["ks"], lhs=d["lhs"], rhs=d["rhs"],
                            inc_rhs=d["inc_rhs"], nx=d["nx"], crn_rel=d["crn_rel"])
    pd.DataFrame(rows).to_csv(outdir / "current_profile.csv", index=False)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"elapsed {elapsed:.1f}s -> {outdir}")
    for tau, sd in summary["per_tau"].items():
        print(f"\n=== tau={tau} ===")
        print(f"  contact -<||X||^2>            = {sd['contact']:.5f}")
        print(f"  accumulated non-conservation  LHS {sd['acc_nonconservation_lhs']:+.5f} +/- {sd['acc_nonconservation_lhs_sem']:.5f} (z={sd['z_acc_lhs']:.2f})")
        print(f"                                RHS {sd['acc_nonconservation_rhs']:+.5f} +/- {sd['acc_nonconservation_rhs_sem']:.5f} (z={sd['z_acc_rhs']:.2f})")
        print(f"  closure LHS==RHS   z(acc diff) = {sd['z_acc_lhs_minus_rhs']:.2f}   max|z_closure|/k = {sd['max_abs_z_closure']:.2f}")
        print(f"  conserved-ref rejection  max|z| = {sd['max_abs_z_conserved']:.2f} (non-contact {sd['max_abs_z_conserved_noncontact']:.2f})")
        print(f"  CRN telescoping max rel resid  = {sd['crn_max_rel']:.2e}")


if __name__ == "__main__":
    main()
