import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sgd_wti_sec6_dwc.config import build_preset, output_root
from sgd_wti_sec6_dwc.experiments import run_dwc_family_protocol
from sgd_wti_sec6_dwc.io_utils import ensure_dirs, save_json
from sgd_wti_sec6_dwc.plotting import plot_dwc_main, plot_dwc_summary


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript-grade Section 6 defect-aware Ward control benchmark results.")
    parser.add_argument("--preset", choices=["paper"], default="paper", help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = build_preset(args.preset)
    root = output_root(PROJECT_ROOT)
    dirs = ensure_dirs(root)
    save_json(dirs["logs"] / "run_manifest.json", cfg)

    algorithm_cfg = {**cfg["algorithm"], "version": cfg["version"]}
    data = run_dwc_family_protocol(algorithm_cfg, root, show_progress=bool(cfg["run"]["show_progress"]))
    plot_dwc_main(data, dirs["figures"])
    plot_dwc_summary(data, dirs["figures"])
    print(f"Saved figures and data under: {root}")


if __name__ == "__main__":
    main()
