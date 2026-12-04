import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sgd_wti_sec5_figures.config import build_preset, output_root
from sgd_wti_sec5_figures.exactness import run_exactness, run_exactness_onestep
from sgd_wti_sec5_figures.experiments import (
    run_balance_selection,
    run_defect_remainder,
    run_discrete_bridge,
    run_mixed_response,
    run_observable_defect,
    run_response_closure,
)
from sgd_wti_sec5_figures.io_utils import ensure_dirs, save_json
from sgd_wti_sec5_figures.plotting import (
    plot_balance_selection,
    plot_defect_remainder,
    plot_discrete_bridge,
    plot_mixed_response,
    plot_observable_defect,
    plot_response_closure,
)


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript-aligned SGD-WTI Section 5 figures and data.")
    parser.add_argument("--preset", choices=["paper"], default="paper", help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--only", choices=["all", "fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7"], default="all", help="Generate only one figure group.")
    args = parser.parse_args()

    cfg = build_preset(args.preset)
    run_id = args.run_id or cfg["version"]
    root = output_root(PROJECT_ROOT, run_id)
    dirs = ensure_dirs(root)

    manifest = dict(cfg)
    manifest["effective_run_id"] = run_id
    manifest["selected_target"] = args.only
    save_json(dirs["logs"] / "run_manifest.json", manifest)

    show_progress = bool(cfg["run"]["show_progress"])

    if args.only in {"all", "fig1"}:
        bridge_cfg = {**cfg["bridge"], "version": run_id}
        bridge = run_discrete_bridge(bridge_cfg, root, show_progress=show_progress)
        plot_discrete_bridge(bridge, dirs["figures"])

    if args.only in {"all", "fig2"}:
        response_cfg = {**cfg["response"], "version": run_id}
        response = run_mixed_response(response_cfg, root, show_progress=show_progress)
        plot_mixed_response(response, dirs["figures"])

    if args.only in {"all", "fig3"}:
        balance_cfg = {**cfg["balance"], "version": run_id}
        balance = run_balance_selection(balance_cfg, root, show_progress=show_progress)
        plot_balance_selection(balance, dirs["figures"])

    if args.only in {"all", "fig4"}:
        observable_cfg = {**cfg["observable_defect"], "version": run_id}
        observable = run_observable_defect(observable_cfg, root, show_progress=show_progress)
        plot_observable_defect(observable, dirs["figures"])

    if args.only in {"all", "fig5"}:
        closure_cfg = {**cfg["response_closure"], "version": run_id}
        closure = run_response_closure(closure_cfg, root, show_progress=show_progress)
        plot_response_closure(closure, dirs["figures"])

    if args.only in {"all", "fig6"}:
        remainder_cfg = {**cfg["defect_remainder"], "version": run_id}
        remainder = run_defect_remainder(remainder_cfg, root, show_progress=show_progress)
        plot_defect_remainder(remainder, dirs["figures"])

    if args.only in {"all", "fig7"}:
        ex_cfg = dict(cfg["exactness"])
        onestep = run_exactness_onestep(
            {**ex_cfg, "ensemble": ex_cfg["onestep_ensemble"]}, root, show_progress=show_progress)
        trajectory = run_exactness(ex_cfg, root, show_progress=show_progress)
        from sgd_wti_sec5_figures.plotting import plot_exactness
        plot_exactness(trajectory, onestep, dirs["figures"])
        print("exactness one-step:")
        print(onestep.to_string(index=False))

    print(f"Saved figures and data under: {root}")


if __name__ == "__main__":
    main()
