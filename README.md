# The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads

Kangqiao Liu · AAAI 2027

[Extended paper with the technical supplement](paper/extended-version.pdf) · [Technical supplement](paper/supplement.pdf) · [Single-document LaTeX source](paper/extended-source.tar.gz)

This repository contains the experimental code, inputs, measurements and figures for the paper. The two PDFs use the same numbering for the technical supplement.

## Reproduce the reported numbers

Run the following commands from the repository root. `tables/` already contains the generated values.

```sh
python tools/make_numbers.py
```

This reads the archived measurements in `data/` and generates `tables/numbers.tex`, `tables/control_table_rows.tex` and `tables/genericity_table_rows.tex`. The Fashion-MNIST comparisons in Fig. 3 are in `data/realdata/bridge/` and `data/realdata/control/`. Section 5's within-seed step-size and log norm-ratio measurements are in `data/scale_geometry/downstream_utility/seed_metrics.csv`. For each seed the standard deviations are measured over the last quarter of training. The reported percentage changes are means of the paired DWC-F/SGD ratios at the same weight decay.

## Python environment

The experiments ran with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, pandas 2.3.3, Matplotlib 3.9.4 and PyTorch 2.8.0. Install compatible packages from [requirements.txt](requirements.txt):

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The CIFAR-10 runs use CPU tensors in double precision. Numba accelerates the diagonal-model calculations. The scale-geometry package's optional batch-normalization experiment also uses scikit-learn.

## Experiments

| Directory under `experiments/` | Measurements |
|---|---|
| `theorem_checks` | Integrated drift, lagged response, defect closure, step-size scaling and the quartic correction |
| `defect_control` | Paired controller comparisons and feedback-gain sweeps |
| `nonlinear_mlp` | Drift, control and response on a two-layer ReLU teacher–student model |
| `scale_geometry` | Weight decay, clipping, effective steps and log norm ratios |
| `realdata` | Fashion-MNIST, batch size, depth, loss and score-estimation comparisons |
| `cifar_convnet` | Two symmetry channels and feedback control in the CIFAR-10 convolutional network |

Each directory has a `scripts/generate_all.py` entry point. The following commands reproduce the main Fashion-MNIST comparison and the diagonal-model stability experiment.

```sh
python experiments/realdata/scripts/generate_all.py --only base
python experiments/scale_geometry/scripts/p1_2_downstream_utility.py
```

For the CIFAR-10 drift measurement, download the dataset first:

```sh
python tools/download_cifar10.py
python experiments/cifar_convnet/scripts/generate_all.py --only bridge
```

The experiment drivers write to their local `outputs/` directories. The dedicated downstream-utility script writes the paired measurements into `data/scale_geometry/downstream_utility/`. To refresh the archived outputs and their LaTeX tables after rerunning the drivers, run `python tools/sync_outputs.py` followed by `python tools/make_numbers.py`. The published figure files are in `figures/`.

## Data and attribution

Fashion-MNIST is included under its MIT license in `data_cache/fashion_mnist/`. CIFAR-10 is not redistributed in this repository; fetch it from the official release before running the CIFAR-10 experiments:

```sh
python tools/download_cifar10.py
```

The script downloads the official CIFAR-10 Python archive and stores individually gzipped batches in `data_cache/cifar10/`, which the experiment driver reads in the original training-row order so that the same seed selects the same images.

- Fashion-MNIST was released by Han Xiao, Kashif Rasul and Roland Vollgraf at Zalando. The original IDX files and the upstream MIT notice are in `data_cache/fashion_mnist/`. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- CIFAR-10 was prepared by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

The [MITNC-1.0 license](LICENSE) covers the author's original code in the current distribution. The PDFs, third-party datasets (including Fashion-MNIST), and their original copyright and license notices are excluded from this grant. Rights already granted under the previous MIT license remain unaffected.
