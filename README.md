# Taylor-flow ML and CFD

Processed hydrodynamic data, trained machine-learning pipelines, source notebooks
and VOF visualization exports associated with the manuscript **Customizing
cluster-based catalysts and reaction systems for continuous flow H2O2
photosynthesis**.

Gas-bubble and liquid-slug lengths in the ML dataset were obtained from
visualizations of transient volume-of-fluid (VOF) simulations. The repository
contains 143 ML records, a grouped split of 107 training and 36 test records,
24 fitted pipelines, and 596 VOF JPG exports. The images form 298 paired
phase-fraction/pathline cases. Image-case identifiers do not assert a row-by-row
link to the 143 ML records.

## Repository contents

| Directory | Contents |
|---|---|
| `src/taylor_flow_ml/` | Shared feature transformation, model paths and output exporter |
| `scripts/` | Training, inference, plotting, dataset preparation and verification |
| `notebooks/` | Training, publication plotting and example inference notebooks |
| `data/raw/` | Original simulation-derived measurement table, XLSX and CSV |
| `data/processed/` | Dimensionless dataset used by the models |
| `data/splits/` | Saved group-based training and test partitions |
| `data/vof_images/` | Renamed phase-fraction and pathline JPG files |
| `data/metadata/` | Image manifests, paired-case index and directory mapping |
| `models/` | Fitted pipelines, registry, full model parameters and hyperparameters |
| `results/` | Metrics, sample predictions, CV summaries, tuning tables and supplied figures |
| `docs/` | Data dictionary, naming conventions, provenance and complete renaming map |
| `runs/` | Locally generated outputs; ignored by Git |

## Quick start

Python 3.12 is recommended. From this directory:

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` on Windows PowerShell, or
`source .venv/bin/activate` on Linux/macOS. Then:

```bash
python -m pip install -r requirements.txt
python scripts/verify_reproducibility.py
python scripts/predict_lengths.py
python scripts/plot_results.py --formats png
```

The verification checks feature construction, the saved grouped split, all 24
fitted pipelines, 48 train/test R2 or ROC-AUC values, regression predictions and
the hashes of all 596 renamed images. It does not rerun hyperparameter searches
or SHAP analysis. The supplied models were serialized with scikit-learn 1.7.2
and XGBoost 3.2.0; use these versions when loading them. Other dependency pins
describe the environment used for inference checks, not a recovered complete
historical training environment.

## Rebuild data or train new models

```bash
python scripts/prepare_dataset.py
python scripts/train_models.py
python scripts/plot_results.py --artifact-root runs/training --output-dir runs/training/figures
```

Full randomized searches are computationally expensive. Original model settings,
search spaces, scoring, grouped validation and target transformations are
retained. New fits are written under `runs/training/`; the archived pipelines in
`models/` are preserved. A `working_outputs/` directory contains the training
notebook's intermediate output layout. The exporter places final artifacts in
the same normalized `models/`, `data/` and `results/` layout used here.

Notebook users can install the optional tools and open the `notebooks/` folder:

```bash
python -m pip install -r requirements-analysis.txt
python -m jupyter lab
```

The plotting notebook and `scripts/plot_results.py --with-shap` optionally
recompute SHAP. Cached notebook outputs were removed. See the notebook code for
its original sampling and explanation settings.

## Data and model conventions

The five model inputs are `logRe`, `logCa`, `logLam`, `logPhi` and `logChi`.
Input logarithms use base 10. Regression estimators predict the natural
logarithm of dimensionless length, so apply `exp()` to `pipeline.predict(X)`.
All archived pipelines include their fitted preprocessing steps.

| Original target | Model subdirectory | Meaning |
|---|---|---|
| `Ll_star` | `models/regression/liquid_slug_length/` | Liquid-slug length divided by liquid/main-channel width |
| `Lg_star` | `models/regression/gas_bubble_length/` | Gas-bubble length divided by liquid/main-channel width |
| `Lsum_star` | `models/regression/unit_cell_length/` | Sum of the two dimensionless lengths, fitted independently |
| `y_circulation` | `models/classification/internal_circulation/` | Supplied YES/NO labels encoded as 1/0 |

The original table column names are retained for numerical and code
compatibility. In particular, `LL(m)` and `LG(m)` are channel widths, while
`LL(um)` and `LG(um)` are measured liquid-slug and gas-bubble lengths.

## VOF image naming

Example:

`data/vof_images/layout_t/wg_0p2_mm/phase_fraction/viscosity_sweep/ul_0p01_m_s/mu_0p001_pa_s.jpg`

`layout_t` and `layout_g1` preserve the original family tags. Width and sweep
parameter meanings are inferred from the original directory labels and the
dataset. The nested `ul` values are interpreted as nominal liquid velocity
under the notebook's fixed-depth convention. Original flow-ratio numbers are
retained as `ratio_a_to_b`; the numerator/denominator assignment was not
independently confirmed. These images have no inferred time stamps.

Every image is preserved byte-for-byte. Use
`data/metadata/vof_image_manifest.csv` for original paths, new paths, inferred
metadata and SHA-256 checksums. See [naming conventions](docs/naming_conventions.md)
and [data dictionary](docs/data_dictionary.md). The supplied VOF files are image
exports, rather than CFD solver input/checkpoint files.

## Provenance

Scientific data values, saved model bytes and supplied figures are preserved.
Output spreadsheets were converted to CSV; filenames and source-code paths
were standardized. See [the renaming map](docs/file_renaming_map.csv) and
[reproducibility details](docs/reproducibility.md). This repository preparation
does not establish a public DOI or publish a GitHub repository.
