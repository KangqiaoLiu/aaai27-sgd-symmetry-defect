import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sgd_wti_nonlinear_mlp.closure import run_response_closure
from sgd_wti_nonlinear_mlp.config import build_preset, output_root
from sgd_wti_nonlinear_mlp.experiments import run_bridge, run_control, run_restoring
from sgd_wti_nonlinear_mlp.io_utils import ensure_dirs, save_json
from sgd_wti_nonlinear_mlp.plotting import plot_nonlinear_mlp, plot_response_closure


def main():
    parser = argparse.ArgumentParser(description="Nonlinear two-layer ReLU validation of the SGD-WTI drift bookkeeping and orbit control.")
    parser.add_argument("--preset", choices=["paper"], default="paper", help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = build_preset(args.preset)
    root = output_root(PROJECT_ROOT)
    dirs = ensure_dirs(root)
    save_json(dirs["logs"] / "run_manifest.json", cfg)

    show = bool(cfg["run"]["show_progress"])
    bridge = run_bridge(cfg["bridge"], root, show_progress=show)
    restoring = run_restoring(cfg["restoring"], root, show_progress=show)
    control = run_control(cfg["control"], root, show_progress=show)
    plot_nonlinear_mlp(bridge, restoring, control, dirs["figures"])
    closure = run_response_closure(cfg["closure"], root, show_progress=show)
    plot_response_closure(closure, dirs["figures"])
    print("closure:", closure["summary"])

    # Second hidden width: bridge and control only, for the width-sensitivity check.
    bridge_wide = run_bridge(cfg["bridge_wide"], root, show_progress=show)
    control_wide = run_control(cfg["control_wide"], root, show_progress=show)

    print("bridge:", bridge["summary"])
    print("restoring:")
    print(restoring["stats"].to_string(index=False))
    print("control:")
    print(control["summary"].to_string(index=False))
    print("bridge_wide:", bridge_wide["summary"])
    print("control_wide:")
    print(control_wide["summary"].to_string(index=False))
    print(f"Saved figures and data under: {root}")


if __name__ == "__main__":
    main()
