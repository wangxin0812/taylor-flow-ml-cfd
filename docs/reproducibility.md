# Reproducibility and provenance

## Preserved materials

The original measurement table contains 143 records, no missing entries and no
identical full rows. There are 136 distinct combinations of the six input
columns: some inputs recur with different measured lengths. All records are
retained. The processed dataset has 29 columns. The saved split contains 107
training rows in 28 groups and 36 test rows in eight groups; groups do not
overlap. Test size 0.2 applies to groups rather than an exact fraction of rows.

All 24 serialized pipelines, 596 image exports and supplied result figures are
unchanged in content. XLSX output tables were converted to CSV. The original
input XLSX is also retained. Notebook cached outputs and automatic checkpoint
copies are omitted. Filename changes and derived file exports are listed in
`file_renaming_map.csv`.

## Training recipe

Six regressors are fitted separately to each of the three length targets:
decision tree, random forest, gradient boosting, Ridge, RBF SVR and XGBoost.
The six classifiers are logistic regression, decision tree, random forest,
gradient boosting, RBF SVC and XGBoost. Preprocessing is part of each fitted
pipeline; median imputation is used, with standard scaling for linear and
support-vector models.

Holdout splitting and model search use seed 0. Regression tuning uses five-fold
GroupKFold and R2 after inverse transformation to dimensionless length.
Classification tuning uses StratifiedGroupKFold where available and average
precision. RandomizedSearchCV evaluates 180 parameter settings per model,
or 300 for SVR/SVC. Search-space definitions are preserved in the original
training cells and exported training script. Supplied cross-validation tables
contain the best 50 candidates, not the entire search history. A later optional
SHAP section uses sampling seed 42; plotting has its own original sampling
settings. Full searches and SHAP were not rerun during repository organization.

## Verification

`python scripts/verify_reproducibility.py` reconstructs features and the split,
reloads the 24 pipelines, recomputes saved R2/ROC-AUC values and regression
predictions, and verifies model/image hashes. In the compatible inspection
environment, maximum differences in the 48 archived metrics were below 1e-7
and regression predictions differed by less than 4e-6. This is an inference
and file-integrity check, not new external scientific validation.

scikit-learn model metadata specifies version 1.7.2, and XGBoost booster
metadata specifies version 3.2.0. Notebook metadata records Python 3.13.9;
checks were run with Python 3.12 and the pinned inference environment.
Using scikit-learn 1.8.0 with these serialized imputers caused compatibility
errors. The complete historical analysis environment was not supplied.

Image parameter names include inferences from source labels and recorded
parameter levels. The source-to-table measurement mapping has not been
independently established. The VOF exports are JPG visualizations; solver
input files and transient field checkpoints are not part of the supplied
materials. See `naming_conventions.md` for the inference basis.
