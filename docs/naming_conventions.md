# Naming conventions

File and directory names use ASCII lowercase `snake_case`, apart from standard
repository entry filenames such as `README.md`. Decimal points inside image
parameter values use `p`: `0.001` becomes `0p001`. Units are included where a
physical interpretation is supported; source family labels are preserved.

## Source code and tabular data

| Original item | Repository item |
|---|---|
| UUID-named training notebook | `notebooks/01_train_and_evaluate_models.ipynb` |
| Long plotting notebook name | `notebooks/02_plot_model_results.ipynb` |
| `for sisso.xlsx` | `data/raw/simulation_measurements.xlsx` and CSV copy |
| `01_dataset/dimensionless_dataset.xlsx` | `data/processed/dimensionless_dataset.csv` |
| `03_split/train_split.xlsx` | `data/splits/train.csv` |
| `model_reg_Ll_star_SVR_RBF_tuned.joblib` | `models/regression/liquid_slug_length/svr_rbf.joblib` |

Model abbreviations are lowercase in filenames. Scientific variable names and
model labels inside the data tables are retained from the original analysis.
Original output figures retain their content, with lowercase path names.

## VOF directory mapping

| Source label | Standardized label | Basis |
|---|---|---|
| `T`, `T 0.2`, `T 0.6` | `layout_t/wg_1_mm`, `wg_0p2_mm`, `wg_0p6_mm` | Original family tag retained; width inferred |
| `g 1 1`, `g 1 0.2`, `g 1 0.6` | Corresponding folders under `layout_g1/` | Original family tag retained; width inferred |
| `contour` | `phase_fraction` | Phase-fraction display in source images |
| `jixian` | `pathlines` | Source image footer identifies pathlines |
| `ls` | `flow_ratio_sweep` | Ratio-like source filenames |
| `nd` | `viscosity_sweep` | Source abbreviation and viscosity values in the ML table |
| `bmzl` | `surface_tension_sweep` | Source abbreviation and surface-tension values in the ML table |
| Nested `0.01`, `0.05`, `0.1` | `ul_0p01_m_s`, `ul_0p05_m_s`, `ul_0p1_m_s` | Inferred nominal liquid velocity |
| `1-2.jpg` | `ratio_1_to_2.jpg` | Original ratio order retained, orientation unverified |
| Viscosity `0.001.jpg` | `mu_0p001_pa_s.jpg` | Inferred viscosity value with unit |
| Surface tension `0.03.jpg` | `sigma_0p03_n_m.jpg` | Inferred surface-tension value with unit |

The outer levels in the viscosity and surface-tension sweeps are interpreted
as nominal liquid velocities: with w_l=h=1 mm, 0.01, 0.05 and 0.1 m/s correspond
to Q_l=0.6, 3 and 6 mL/min. These flow rates appear as the repeated levels in
the measurement table. The implemented feature builder includes EPS terms;
the folder labels describe nominal values, not those small numerical offsets.

Inferred labels do not establish a verified mapping between images and ML
rows. `vof_####` identifies an original paired image case only. No missing
image, extra time frame or scientific measurement has been created.
