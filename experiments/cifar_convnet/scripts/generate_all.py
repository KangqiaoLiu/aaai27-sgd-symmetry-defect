import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sgd_wti_cifar.benchmarks import load_cifar10
from sgd_wti_cifar.config import build_preset, dataset_cache_root, output_root
from sgd_wti_cifar.experiments import run_bridge, run_control
from sgd_wti_cifar.io_utils import ensure_dirs, save_json
from sgd_wti_cifar.plotting import plot_cifar


def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 convolutional validation of the SGD-WTI online drift bookkeeping and orbit control.")
    parser.add_argument("--preset", choices=["paper"], default="paper", help=argparse.SUPPRESS)
    parser.add_argument("--only", choices=["all", "bridge", "control"], default="all")
    args = parser.parse_args()

    cfg = build_preset(args.preset)
    root = output_root(PROJECT_ROOT)
    dirs = ensure_dirs(root)
    save_json(dirs["logs"] / "run_manifest.json", cfg)

    raw = load_cifar10(dataset_cache_root(PROJECT_ROOT))
    show = bool(cfg["run"]["show_progress"])
    bridge = control = None
    if args.only in {"all", "bridge"}:
        bridge = run_bridge(cfg["bridge"], raw, root, show_progress=show)
        print("bridge:", bridge["summary"])
    if args.only in {"all", "control"}:
        control = run_control(cfg["control"], raw, root, show_progress=show)
        print("control:")
        print(control["summary"].to_string(index=False))
    if bridge is not None and control is not None:
        plot_cifar(bridge, control, dirs["figures"])
    print(f"Saved figures and data under: {root}")


if __name__ == "__main__":
    main()
