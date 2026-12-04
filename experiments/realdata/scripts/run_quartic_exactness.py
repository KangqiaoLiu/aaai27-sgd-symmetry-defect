"""Quartic Noether potential on the Fashion-MNIST ReLU network.

Every review round objected that the O(eta^3) discreteness content -- the only
part of the exact finite-step law that goes strictly beyond the second-order
continuum level -- is exhibited only on the synthetic diagonal two-block model.
This lane moves that test onto the same real-data network the rest of the paper
uses.

Construction.  For hidden neuron i write

    u_i = 1/2 (||W_{i,:}||^2 - ||V_{:,i}||^2),        X_i = (W_{i,:}, -V_{:,i}).

ReLU positive homogeneity makes W_{i,:} -> lam W_{i,:}, V_{:,i} -> V_{:,i}/lam an
exact symmetry of the network function, so X_i . grad l = 0 for *every* sample.
Hence for any phi, C = sum_i phi(u_i) has grad C = sum_i phi'(u_i) X_i and is a
legitimate per-sample symmetry generator.  Taking

    phi(u) = u/2 + (beta/8) u^2

gives a NON-quadratic Noether potential on a real network.  Per-sample
orthogonality kills the O(eta) motion exactly, so one SGD step gives

    du_i = (eta^2/2) kappa_i,   kappa_i = ||ghat_{W_i}||^2 - ||ghat_{V_i}||^2

and therefore

    dC/eta = (eta/2) sum_i (1/2 + (beta/4) u_i) kappa_i          <- second-order level
           + (beta/32) eta^3 sum_i kappa_i^2                     <- O(eta^3) discreteness

The beta factor is why this term vanishes identically for the quadratic
potentials used elsewhere in the paper.

Estimator design mirrors the diagonal lane: the measurement and the prediction
use DISJOINT probe streams, so agreement is a statistical event rather than an
identity.  Frozen states, no trajectory is propagated, so any eta is admissible.

Resumable: one .npz per (seed, eta) under outputs/data/realdata/quartic/partial/.
Re-running skips whatever is already on disk.  Kill at any time.

    python3 scripts/run_quartic_exactness.py
    python3 scripts/run_quartic_exactness.py --seeds 4 --probes 20000   # quick look

OUTCOME (2026-07-28, recorded so this is not re-attempted blindly).  This lane
does NOT resolve the O(eta^3) term and its results are not used in the paper.
With exact E[kappa] and 6 seeds x 300k probes at eta = 0.8, the combined |z|
against the second-order level is 0.12 -- the data fit that level with no sign
of rejection -- while adding the predicted cubic term moves agreement to 1.51.
The cubic contribution is 0.53-0.84 of the measurement's own standard error per
seed, i.e. below the noise floor.

The obstacle is effect size, not constructibility.  The construction above is
valid on the real network (verified: the O(eta) coefficient is 1.1e-17 and
du_i = (eta^2/2) kappa_i holds to 9e-13 relative), but the cubic-to-second-order
ratio saturates at about 1.6% and cannot be raised by tuning beta, since both
terms scale with beta and the ratio reduces to (eta^2/4) sum E[kappa^2] /
sum u E[kappa], fixed by the network's own scales.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sgd_wti_realdata.benchmarks import (  # noqa: E402
    batch_indices, batch_mean_grads, initial_params, load_fashion_mnist, subsample_split,
)
from sgd_wti_realdata.config import build_preset, dataset_cache_root, output_root  # noqa: E402
from sgd_wti_realdata.io_utils import ensure_dirs, save_json  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quartic_exact_moments import exact_kappa_moments  # noqa: E402

SEED_BASE = 91000          # disjoint from every existing lane
ETA_GRID = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
BETA = 4.0
WARM_STEPS = 20
WARM_LR = 0.05


def per_neuron(gw: np.ndarray, gv: np.ndarray) -> np.ndarray:
    """kappa_i = ||ghat_{W_i}||^2 - ||ghat_{V_i}||^2 for every hidden neuron."""
    return np.einsum("ij,ij->i", gw, gw) - np.einsum("ji,ji->i", gv, gv)


def invariants(w: np.ndarray, v: np.ndarray) -> np.ndarray:
    return 0.5 * (np.einsum("ij,ij->i", w, w) - np.einsum("ji,ji->i", v, v))


def phi(u: np.ndarray, beta: float) -> np.ndarray:
    return 0.5 * u + (beta / 8.0) * u * u


def run_state(seed: int, cfg: dict, raw: dict, n_probes: int, rng_probe: np.random.Generator):
    """Warm up to a frozen mid-training state and return everything eta-independent."""
    x, y, _, _ = subsample_split(raw, seed, cfg["train_size"], cfg["n_class"])
    w, v = initial_params(seed, cfg["hidden"], cfg["dim"], cfg["n_class"], cfg["init_scale"])
    idx = batch_indices(SEED_BASE + seed, WARM_STEPS, cfg["train_size"], cfg["batch_size"])
    for k in range(WARM_STEPS):
        b = idx[k]
        gw, gv = batch_mean_grads(w, v, x[b], y[b], cfg.get("loss", "squared"))
        w = w - WARM_LR * gw
        v = v - WARM_LR * gv

    u = invariants(w, v)

    # E[kappa] in closed form: no sampling error in the dominant prediction level
    S = cfg["batch_size"]
    mom = exact_kappa_moments(w, v, x, y, S, cfg.get("loss", "squared"))

    # only E[kappa^2] is sampled; it multiplies the small cubic term, so its
    # sampling error enters that term rather than the dominant one
    n = x.shape[0]
    k2 = np.zeros_like(u)
    for _ in range(n_probes):
        b = rng_probe.integers(0, n, size=S)
        gw, gv = batch_mean_grads(w, v, x[b], y[b], cfg.get("loss", "squared"))
        kap = per_neuron(gw, gv)
        k2 += kap * kap
    k2 /= n_probes
    return dict(w=w, v=v, x=x, y=y, u=u,
                kappa_grad=mom["grad_part"], Ek=mom["Ek"], Ek2=k2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--probes", type=int, default=60000, help="probe batches per stream per state")
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = build_preset("paper")["bridge"]
    cfg = {**cfg, "dim": 784, "n_class": 10, "hidden": 128}
    raw = load_fashion_mnist(dataset_cache_root(PROJECT_ROOT))
    root = output_root(PROJECT_ROOT)
    ensure_dirs(root)
    part = root / "data" / "realdata" / "quartic" / "partial"
    part.mkdir(parents=True, exist_ok=True)

    todo = [(s, e) for s in range(args.seeds) for e in ETA_GRID
            if args.force or not (part / f"s{s}_eta{e:g}.npz").exists()]
    if not todo:
        print("nothing to do -- every (seed, eta) already on disk")
    print(f"{len(todo)} of {args.seeds*len(ETA_GRID)} (seed, eta) cells remaining\n")

    cur_seed, st = None, None
    for seed, eta in todo:
        if seed != cur_seed:
            print(f"[state] seed {seed}: warming {WARM_STEPS} steps, {args.probes} prediction probes")
            st = run_state(seed, cfg, raw, args.probes, np.random.default_rng(SEED_BASE + 7717 + seed))
            cur_seed = seed

        # measurement stream A: disjoint from the prediction stream B above
        rng_a = np.random.default_rng(SEED_BASE + 313 + 1000 * seed + int(round(eta * 1000)))
        n = st["x"].shape[0]
        S = cfg["batch_size"]
        acc = 0.0
        acc2 = 0.0
        for _ in range(args.probes):
            b = rng_a.integers(0, n, size=S)
            gw, gv = batch_mean_grads(st["w"], st["v"], st["x"][b], st["y"][b], cfg.get("loss", "squared"))
            kap = per_neuron(gw, gv)
            du = 0.5 * eta * eta * kap
            dC = float(np.sum(phi(st["u"] + du, args.beta) - phi(st["u"], args.beta)))
            acc += dC
            acc2 += dC * dC
        meas = acc / args.probes / eta
        var = max(acc2 / args.probes - (acc / args.probes) ** 2, 0.0)
        sem = float(np.sqrt(var / args.probes)) / eta

        coef = 0.5 + 0.25 * args.beta * st["u"]
        second = 0.5 * eta * float(np.sum(coef * st["Ek"]))
        cubic = (args.beta / 32.0) * eta ** 3 * float(np.sum(st["Ek2"]))
        exact = second + cubic
        noise_only = 0.5 * eta * float(np.sum(coef * (st["Ek"] - st["kappa_grad"])))

        np.savez(part / f"s{seed}_eta{eta:g}.npz",
                 seed=seed, eta=eta, beta=args.beta, measured=meas, sem=sem,
                 second=second, exact=exact, cubic=cubic, noise_only=noise_only,
                 probes=args.probes)
        z_sec = (meas - second) / sem if sem > 0 else np.nan
        z_exa = (meas - exact) / sem if sem > 0 else np.nan
        print(f"  eta={eta:<5g} meas={meas:+.4e} sem={sem:.1e} | "
              f"z_second={z_sec:+7.2f}  z_exact={z_exa:+7.2f}  cubic/second={cubic/second if second else float('nan'):+.3f}")

    save_json(root / "logs" / "quartic_status.json",
              {"eta_grid": ETA_GRID, "beta": args.beta, "seeds": args.seeds, "probes": args.probes})
    print(f"\npartials in {part}")


if __name__ == "__main__":
    main()
