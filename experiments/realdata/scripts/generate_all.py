import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sgd_wti_realdata.benchmarks import load_fashion_mnist
from sgd_wti_realdata.config import build_preset, dataset_cache_root, output_root
from sgd_wti_realdata.experiments import run_bridge, run_bridge_depth, run_control
from sgd_wti_realdata.genericity import run_control_ablation, run_genericity_init, run_genericity_sweep
from sgd_wti_realdata.io_utils import ensure_dirs, save_json
from sgd_wti_realdata.plotting import plot_realdata


def main():
    parser = argparse.ArgumentParser(
        description="Fashion-MNIST validation of the SGD-WTI online drift bookkeeping and orbit control.")
    parser.add_argument("--preset", choices=["paper"], default="paper", help=argparse.SUPPRESS)
    parser.add_argument("--only",
                        choices=["all", "base", "ce", "noshuffle", "depth", "genericity", "genericity_init", "ablation"],
                        default="all",
                        help="Which lanes to run (base = squared-loss bridge + control).")
    args = parser.parse_args()

    cfg = build_preset(args.preset)
    root = output_root(PROJECT_ROOT)
    dirs = ensure_dirs(root)
    save_json(dirs["logs"] / "run_manifest.json", cfg)

    raw = load_fashion_mnist(dataset_cache_root(PROJECT_ROOT))
    show = bool(cfg["run"]["show_progress"])
    if args.only in {"all", "base"}:
        bridge = run_bridge(cfg["bridge"], raw, root, show_progress=show)
        control = run_control(cfg["control"], raw, root, show_progress=show)
        plot_realdata(bridge, control, dirs["figures"])
        print("bridge:", bridge["summary"])
        print("control:")
        print(control["summary"].to_string(index=False))
    if args.only in {"all", "ce"}:
        bridge_ce = run_bridge(cfg["bridge_ce"], raw, root, show_progress=show)
        print("bridge_ce:", bridge_ce["summary"])
    if args.only in {"all", "noshuffle"}:
        bridge_noshuffle = run_bridge(cfg["bridge_noshuffle"], raw, root, show_progress=show)
        print("bridge_noshuffle:", bridge_noshuffle["summary"])
    if args.only in {"all", "depth"}:
        bridge_depth = run_bridge_depth(cfg["bridge_depth"], raw, root, show_progress=show)
        print("bridge_depth:", bridge_depth["summary"])
    if args.only in {"all", "genericity"}:
        grid = run_genericity_sweep(cfg["genericity"], raw, root, show_progress=show)
        print("genericity:")
        print(grid.to_string(index=False))
    if args.only in {"all", "genericity", "genericity_init"}:
        grid_init = run_genericity_init(cfg["genericity"], raw, root, show_progress=show)
        print("genericity_init:")
        print(grid_init.to_string(index=False))
    if args.only in {"all", "ablation"}:
        abl = run_control_ablation(cfg["control_ablation"], raw, root, show_progress=show)
        print("control_ablation:")
        print(abl.to_string(index=False))
    print(f"Saved figures and data under: {root}")


if __name__ == "__main__":
    main()
