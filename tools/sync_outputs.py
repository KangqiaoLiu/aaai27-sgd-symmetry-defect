"""Sync experiment outputs into the top-level data/ and figures/ trees.

Copies the per-experiment outputs (data lanes, run manifests, figures) into the
canonical locations consumed by tools/make_numbers.py and the manuscript, and
mirrors the figures into the AAAI submission package.  Run from anywhere:

    python3 tools/sync_outputs.py
"""
from __future__ import annotations

import filecmp
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_MAP = {
    "experiments/theorem_checks/outputs/data/fig1_discrete_bridge": "data/theorem_checks/discrete_bridge",
    "experiments/theorem_checks/outputs/data/fig2_mixed_response": "data/theorem_checks/mixed_response",
    "experiments/theorem_checks/outputs/data/fig3_balance_selection": "data/theorem_checks/restoring_tendency",
    "experiments/theorem_checks/outputs/data/fig4_observable_defect": "data/theorem_checks/ordinary_observable_defect",
    "experiments/theorem_checks/outputs/data/fig5_response_closure": "data/theorem_checks/response_closure",
    "experiments/theorem_checks/outputs/data/fig6_defect_remainder": "data/theorem_checks/defect_remainder",
    "experiments/theorem_checks/outputs/data/fig7_exactness": "data/theorem_checks/exactness",
    "experiments/realdata/outputs/data/realdata/bridge": "data/realdata/bridge",
    "experiments/realdata/outputs/data/realdata/control": "data/realdata/control",
    "experiments/realdata/outputs/data/realdata/bridge_ce": "data/realdata/bridge_ce",
    "experiments/realdata/outputs/data/realdata/bridge_noshuffle": "data/realdata/bridge_noshuffle",
    "experiments/realdata/outputs/data/realdata/bridge_depth3": "data/realdata/bridge_depth3",
    "experiments/realdata/outputs/data/realdata/genericity": "data/realdata/genericity",
    "experiments/realdata/outputs/data/realdata/genericity_init": "data/realdata/genericity_init",
    "experiments/realdata/outputs/data/realdata/control_ablation": "data/realdata/control_ablation",
    "experiments/realdata/outputs/data/realdata/bridge_bs16": "data/realdata/bridge_bs16",
    "experiments/realdata/outputs/data/realdata/bridge_bs32": "data/realdata/bridge_bs32",
    "experiments/realdata/outputs/data/realdata/bridge_bs64": "data/realdata/bridge_bs64",
    "experiments/realdata/outputs/data/realdata/bridge_bs128": "data/realdata/bridge_bs128",
    "experiments/realdata/outputs/data/realdata/bridge_bs256": "data/realdata/bridge_bs256",
    "experiments/nonlinear_mlp/outputs/data/nonlinear_mlp/response_closure": "data/nonlinear_mlp/response_closure",
    "experiments/realdata/outputs/data/realdata/response_closure": "data/realdata/response_closure",
    "experiments/cifar_convnet/outputs/data/cifar_convnet/bridge": "data/cifar_convnet/bridge",
    "experiments/cifar_convnet/outputs/data/cifar_convnet/control": "data/cifar_convnet/control",
}

EXTRA_FILES = {
    "experiments/defect_control/outputs/data/defect_control/beta_sensitivity.csv": "data/defect_control/beta_sensitivity.csv",
    "experiments/defect_control/outputs/data/defect_control/beta_sensitivity_seeds.csv": "data/defect_control/beta_sensitivity_seeds.csv",
}

MANIFEST_MAP = {
    "experiments/theorem_checks/outputs/logs/run_manifest.json": "data/theorem_checks/run_manifest_main.json",
    "experiments/realdata/outputs/logs/run_manifest.json": "data/realdata/run_manifest.json",
    "experiments/nonlinear_mlp/outputs/logs/run_manifest.json": "data/nonlinear_mlp/run_manifest.json",
    "experiments/cifar_convnet/outputs/logs/run_manifest.json": "data/cifar_convnet/run_manifest.json",
}

FIGURE_SOURCES = {
    "experiments/theorem_checks/outputs/figures": [
        "discrete_bridge.png",
        "mixed_response.png",
        "response_closure.png",
        "ordinary_observable_defect.png",
        "defect_remainder.png",
        "restoring_tendency.png",
        "exactness.png",
    ],
    "experiments/realdata/outputs/figures": ["realdata_fashion.png"],
    "experiments/defect_control/outputs/figures": ["dwc_trajectories.png", "dwc_summary.png"],
    "experiments/nonlinear_mlp/outputs/figures": ["nonlinear_mlp.png", "mlp_response_closure.png"],
    "experiments/cifar_convnet/outputs/figures": ["cifar_convnet.png"],
    "experiments/scale_geometry/outputs/figures": [
        "scale_geometry_summary.png",
        "scale_geometry_traces.png",
        "predictive_uplift.png",
        "matched_state_gaps.png",
    ],
    "data/theorem_checks/source_response": ["source_response_current.png"],
}



def sync_dir(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.iterdir()):
        if f.is_file():
            target = dst / f.name
            if not target.exists() or not filecmp.cmp(f, target, shallow=False):
                shutil.copy2(f, target)
                n += 1
    return n


def main() -> None:
    for src_rel, dst_rel in DATA_MAP.items():
        src = ROOT / src_rel
        if not src.is_dir():
            print(f"skip (missing): {src_rel}")
            continue
        n = sync_dir(src, ROOT / dst_rel)
        print(f"synced {src_rel} -> {dst_rel} ({n} files updated)")

    for src_rel, dst_rel in EXTRA_FILES.items():
        src = ROOT / src_rel
        if src.is_file():
            (ROOT / dst_rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, ROOT / dst_rel)
            print(f"synced {src_rel} -> {dst_rel}")

    for src_rel, dst_rel in MANIFEST_MAP.items():
        src = ROOT / src_rel
        if src.is_file():
            shutil.copy2(src, ROOT / dst_rel)
            print(f"synced {src_rel} -> {dst_rel}")

    for src_dir_rel, names in FIGURE_SOURCES.items():
        src_dir = ROOT / src_dir_rel
        for name in names:
            src = src_dir / name
            if not src.is_file():
                print(f"skip (missing figure): {src_dir_rel}/{name}")
                continue
            tgt = ROOT / "figures" / name
            tgt.parent.mkdir(parents=True, exist_ok=True)
            if not tgt.exists() or not filecmp.cmp(src, tgt, shallow=False):
                shutil.copy2(src, tgt)
                print(f"figure {name} -> figures")


if __name__ == "__main__":
    main()
