# Release Notes

## v1.1.0-candidate - 2027-01-01 - Unreleased model integration candidate

Working candidate integrating `origin/main` ETL corrections and the
`CA_AKI_Analysis.ipynb` modeling workflow. This candidate is **not tagged**;
the frozen `v1.0.0` tag remains at `79dbb3a`.

### Included

- Corrected ETL and validation from `origin/main`:
  - Separate CIN (`delta >= 0.5` or `ratio >= 1.25`) and KDIGO (`delta >= 0.3`
    or `ratio >= 1.5`) derivations.
  - 1,359 clean rows retained; 161 CIN positives; date range 2020-01-07 to
    2026-01-11.
  - 12 implausible-weight warnings (`weight < 30 kg`) and 6 KDIGO label-mismatch
    warnings; no rows rejected by the corrected ETL.
- Notebook-aligned feature set `2.0.0`: 19 pre-CT features
  (`age`, `sex`, `weight`, `egfr`, `baseline_scr_mg_dl`, 12 binary
  comorbidities, `ct_type`, `ct_indication_group`), with preprocessing fitted
  inside each model pipeline.
- New primary binary model: `random_forest_calibrated` (sigmoid-calibrated
  random forest) with
  - CV PR-AUC `0.2202 +/- 0.0051`
  - CV ROC-AUC `0.6633 +/- 0.0088`
  - CV Brier `0.1009 +/- 0.0002`
  - CV ECE `0.0144 +/- 0.0003`
  - Temporal holdout PR-AUC `0.2789`, ROC-AUC `0.6720`, Brier `0.1042`,
    ECE `0.0186`.
- New experimental secondary severity model: `hist_gradient_boosting`
  (binary macro F1 `0.3800 +/- 0.0073`, balanced accuracy
  `0.4102 +/- 0.0108`; severe CIN recall remains poor).
- Explainability payload in `models/metrics.json`: final-model ROC-AUC
  permutation importance, notebook-reference logistic coefficients/odds ratios,
  and random-forest impurity importance.
- Updated `data/ml/` ignored exports, `models/` artifacts, example predictions,
  README, model card, and release manifest.
- Added a simple web frontend (`python -m src.frontend`) for single-patient
  entry and Excel/CSV file scoring, with browser results, printable output,
  template download, and terminal printing of predictions.
- Added a local `/admin` view for model metadata and experimental 3-class
  severity scoring; the public page shows patient predictions only.

### Candidate decisions

- Feature set `2.0.0` uses the explicit 19-feature pre-CT notebook whitelist;
  one-hot encoding is not materialized in the exported feature CSV.
- Preprocessing uses fold-fitted median imputation for numeric features,
  `OneHotEncoder(handle_unknown="ignore")` for categorical features, and
  scaling only for logistic regression.
- Weights below 30 kg are converted to missing during feature engineering and
  imputed by the model pipeline.
- Primary model selection maximizes mean PR-AUC among candidates with mean ECE
  `<= 0.10`.
- Default high-risk flag threshold remains `0.15` (aligned with the high tier;
  Youden J `0.235` on the evaluated grid, flagging `20.2%`).
- The 18-feature variant dropping `ct_indication_group` was CV-favorable
  (`+0.0062` PR-AUC) but is archived as **not adopted**.
- Severity output remains `experimental_secondary`.

### Verification

- Dataset SHA-256:
  `8fa3c68158df95beb2b73d5ed07d1c89174817bcc93b6ce4d79d5b9a54de5031`
- Temporal holdout split: 871 train / 488 test rows; 101 / 60 positives.
- Test suite: **73/73 passing** with
  `python -m unittest discover -s tests -p "test_*.py" -v`.
- Example inference: 3 synthetic rows scored successfully with
  `random_forest_calibrated`, feature set `2.0.0`.

### Known limitations

- Retrospective single-dataset development; no external validation.
- Sparse severe CIN class (26 cases) limits severity modelling.
- The low-risk tier contains only 30 patients, and temporal tier proportions
  differ from cross-validation.
- Not a medical device; clinical use requires prospective evaluation, local
  validation, and governance review.

### Upgrade notes

No release tag has been created for this candidate yet. The corrected ETL
changes the clean dataset shape and target definitions, and feature set `2.0.0`
changes the artifact feature count from 33 to 19 with in-pipeline
preprocessing. `data/raw/`, `data/extracted/`, and `data/ml/` remain
git-ignored generated data; `.env` remains untracked. Use the commands in
`README.md` to rebuild the dataset and regenerate metrics locally.

## v1.0.0 - 2027-01-01 - Frozen CIN model and inference release

First frozen release of the CIN data pipeline and pre-CT risk model.

### Included

- Leakage-safe pre-CT dataset export (`feature_set_version 1.1.0`, 33 features,
  1,346 clean rows, 161 CIN positives).
- Primary binary CIN model: `hist_gradient_boosting`
  (`models/best_binary_model.joblib`).
- Experimental 3-class severity model: `random_forest`
  (`models/best_3class_model.joblib`), opt-in via `--include-severity`.
- Frozen evaluation metrics (`models/metrics.json`) and release manifest
  (`models/release_manifest.json`).
- Pre-CT inference CLI and module (`src/predict.py`) with validation, risk
  tiers, high-risk flag, optional severity, and row-level issue reporting.
- Documentation: `README.md`, `docs/MODEL_CARD.md`, and synthetic examples in
  `examples/pre_ct_input.csv` and `examples/pre_ct_predictions.csv`.
- Release prerequisites from model commits `19d480f` and `f1bbf4a`:
  validation/leakage guards, dataset builder, model evaluation, temporal
  validation, threshold analysis, permutation importance, and feature ablation.

### Frozen decisions

- Feature set `1.1.0`: 33 features; redundant eGFR-stage one-hots removed.
- Default high-risk flag threshold: `0.15`; risk tiers low `<5%`,
  medium `5% to <15%`, high `>=15%`.
- The 27-feature `without_ct_indication_onehot` ablation was CV-favorable
  (`+0.0079` PR-AUC) but is archived as **not adopted** for this release.
- 3-class severity output is marked `experimental_secondary`; severe CIN
  recall is poor (`2/26`).
- Model artifacts, metrics, and release manifest are tracked in git for a
  self-contained release.

### Verification

- Dataset SHA-256:
  `64f3ae2113732909e7656d2575b6995a1201776343716fd5b31c24625b2d6ff6`
- Primary model CV: PR-AUC `0.2504 +/- 0.0020`, ROC-AUC `0.6809 +/- 0.0029`,
  Brier `0.0999 +/- 0.0002`, ECE `0.0249 +/- 0.0023`.
- Temporal holdout (`<=2023` train, `2024+` test): PR-AUC `0.2255`,
  ROC-AUC `0.6738`, Brier `0.1070`, ECE `0.0356`.
- Test suite: **53/53 passing** with
  `python -m unittest discover -s tests -p "test_*.py" -v`.
- Example inference: 3 synthetic rows scored successfully.

### Known limitations

- Retrospective single-dataset development; no external validation.
- Sparse severe CIN class (26 cases) limits severity modelling.
- Temporal holdout shows lower discrimination and risk overprediction in the
  high-risk tier compared with cross-validation.
- Not a medical device; clinical use requires prospective evaluation, local
  validation, and governance review.

### Upgrade notes

No prior release exists. `data/raw/`, `data/extracted/`, and `data/ml/` remain
git-ignored generated data; `.env` remains untracked. Use the commands in
`README.md` to rebuild the dataset and regenerate metrics locally.
