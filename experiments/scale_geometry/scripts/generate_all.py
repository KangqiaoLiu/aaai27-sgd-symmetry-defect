import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sgd_wti_implications_scale_regime.config import build_preset, output_root
from sgd_wti_implications_scale_regime.experiments import run_exact_only_protocol, run_full_protocol
from sgd_wti_implications_scale_regime.io_utils import ensure_dirs, save_json
from sgd_wti_implications_scale_regime.plotting import (
    plot_bn_regime_maps,
    plot_bn_regime_traces,
    plot_exact_geometry,
    plot_exact_geometry_traces,
    plot_exact_matched_state_gaps,
    plot_exact_predictive_uplift,
)


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate the implication programs for SGD-WTI.')
    parser.add_argument('--preset', choices=['paper', 'smoke'], default='paper')
    parser.add_argument('--run-id', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=['full', 'exact_only'], default='exact_only',
                        help='exact_only reproduces every manuscript figure; full additionally runs the deferred torch/BN lane.')
    args = parser.parse_args()

    run_id = args.run_id or 'current'
    cfg = build_preset(args.preset)
    cfg['run_id'] = run_id
    root = output_root(PROJECT_ROOT, run_id=run_id)
    dirs = ensure_dirs(root)
    save_json(dirs['logs'] / "run_manifest.json", cfg)

    if args.mode == 'exact_only':
        data = run_exact_only_protocol(cfg, root, show_progress=bool(cfg['run']['show_progress']))
        plot_exact_geometry(data, dirs['figures'], run_id)
        plot_exact_geometry_traces(data, dirs['figures'], run_id)
        plot_exact_predictive_uplift(data, dirs['figures'], run_id)
        plot_exact_matched_state_gaps(data, dirs['figures'], run_id)
    else:
        data = run_full_protocol(cfg, PROJECT_ROOT, root, show_progress=bool(cfg['run']['show_progress']))
        plot_exact_geometry(data, dirs['figures'], run_id)
        plot_exact_geometry_traces(data, dirs['figures'], run_id)
        plot_bn_regime_maps(data, dirs['figures'], run_id)
        plot_bn_regime_traces(data, dirs['figures'], run_id)
        plot_exact_predictive_uplift(data, dirs['figures'], run_id)
        plot_exact_matched_state_gaps(data, dirs['figures'], run_id)
    print(f'Saved figures and data under: {root}')


if __name__ == '__main__':
    main()
