"""Batch-size sweep for the Fashion-MNIST bridge lane.

Three review rounds noted that the drift law carries an explicit 1/(2S) factor
in its gradient-noise term while no experiment varies the mini-batch size S.
This lane holds every other hyper-parameter fixed and sweeps S, so that the
predicted 1/S scaling of the noise term -- and the resulting movement of the
near-cancellation point -- become directly testable.

Resumable by construction: each S writes its own output directory and is skipped
on restart if its meta.json already exists.  Kill and re-run at any time.

    python3 scripts/run_batchsize_sweep.py            # run all remaining S
    python3 scripts/run_batchsize_sweep.py --only 64  # run one S
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sgd_wti_realdata.config import build_preset, output_root, dataset_cache_root  # noqa: E402
from sgd_wti_realdata.benchmarks import load_fashion_mnist  # noqa: E402
from sgd_wti_realdata.experiments import run_bridge  # noqa: E402
from sgd_wti_realdata.io_utils import ensure_dirs, save_json  # noqa: E402

# Held fixed at the main bridge lane's values; only S moves.
BATCH_SIZES = [16, 32, 64, 128, 256]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", type=int, default=None, help="run a single batch size")
    ap.add_argument("--force", action="store_true", help="recompute even if present")
    args = ap.parse_args()

    cfg = build_preset("paper")
    root = output_root(PROJECT_ROOT)
    ensure_dirs(root)
    raw = load_fashion_mnist(dataset_cache_root(PROJECT_ROOT))

    todo = [args.only] if args.only else BATCH_SIZES
    done, skipped = [], []

    for S in todo:
        tag = f"_bs{S}"
        out = root / "data" / "realdata" / f"bridge{tag}"
        if (out / "meta.json").exists() and not args.force:
            skipped.append(S)
            print(f"[skip] S={S} already complete at {out}")
            continue

        # Same seed family as the main bridge lane so the comparison is paired
        # across S; only batch_size differs.
        bcfg = {**cfg["bridge"], "batch_size": S, "tag": tag}
        print(f"[run ] S={S}  (steps={bcfg['steps']}, ensemble={bcfg['ensemble']}, lr={bcfg['lr']})")
        res = run_bridge(bcfg, raw, root, show_progress=True)
        s = res["summary"]
        print(f"[done] S={S}: noise_cum={s['cumulative_noise']:.4e} "
              f"pred_cum={s['cumulative_pred']:.4e} obs_cum={s['cumulative_observed']:.4e}"
              if "cumulative_observed" in s else
              f"[done] S={S}: noise_cum={s['cumulative_noise']:.4e} pred_cum={s['cumulative_pred']:.4e}")
        done.append(S)

    save_json(root / "logs" / "batchsize_sweep_status.json",
              {"batch_sizes": BATCH_SIZES, "completed_this_run": done, "skipped_already_done": skipped})
    print(f"\nran {len(done)}, skipped {len(skipped)}; outputs under {root/'data'/'realdata'}/bridge_bs*")


if __name__ == "__main__":
    main()
