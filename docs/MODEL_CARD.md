# CIN Risk Model Card

## Release information

| Item | Value |
| --- | --- |
| Release | `v1.0.0` |
| Frozen date | 2027-01-01 |
| Feature set version | `1.1.0` |
| Primary model | `hist_gradient_boosting` (binary CIN) |
| Experimental secondary model | `random_forest` (3-class severity) |
| Dataset SHA-256 | `64f3ae2113732909e7656d2575b6995a1201776343716fd5b31c24625b2d6ff6` |
| Frozen artifacts | `models/best_binary_model.joblib`, `models/best_3class_model.joblib`, `models/metrics.json`, `models/release_manifest.json` |

## Intended use

- Research and decision-support prototype to estimate CIN risk from data
  available **before** contrast-enhanced CT.
- Primary output: a calibrated binary CIN probability with risk tiers and an
  optional high-risk flag for review.
- Not intended as a standalone diagnostic device, treatment recommendation, or
  substitute for clinical judgement. Independent external validation is
  required before clinical deployment.

## Data summary

- Raw extracted rows: 1,359. Clean rows used for training: 1,346.
- Target: provided `cin_general` label; 161 CIN positives (prevalence 11.96%).
- Date range: 2020-01-24 to 2026-01-11.
- Excluded from features: all post-CT creatinine/label/outcome fields,
  `patient_id`, `ct_date`, source-row fields, and `contrast_volume_ml`
  (excluded because it is exactly `1.5 * weight` across the dataset).
- Training rows have no post-CT fields in the feature matrix; leakage safety is
  enforced by `assert_leakage_safe_features` in `src/validate.py`.

## Features

`feature_set_version 1.1.0` uses 33 numeric pre-CT features:

- Raw pre-CT inputs: `age`, `weight`, `egfr`, `baseline_scr_mg_dl`, 12 binary
  comorbidity/risk fields.
- Derived: `comorbidity_count`, `weight_to_egfr_ratio`, `egfr_below_60`,
  `baseline_scr_ge_1_3`, `age_ge_65`, `sex_male`.
- One-hot encodings: 5 `ct_type` categories and 6 `ct_indication_group`
  categories.
- Removed in 1.1.0: 6 redundant `egfr_stage_*` one-hot columns (39 -> 33
  features), after repeated nested CV showed improved PR-AUC and ROC-AUC.

## Model selection and evaluation

Evaluation used repeated nested stratified cross-validation: 5 outer folds,
2 repeats, 3 inner folds, seed 42. Model selection maximized mean PR-AUC among
candidates with mean ECE `<= 0.10`.

Selected primary model: `HistGradientBoostingClassifier(max_depth=2,
max_iter=100, class_weight=None, random_state=42)`.

### Binary model comparison (mean +/- std across repeated CV)

| Model | PR-AUC | ROC-AUC |
| --- | --- | --- |
| Prevalence baseline | 0.1191 +/- 0.0000 | 0.4975 +/- 0.0000 |
| Clinical baseline (`baseline_scr_mg_dl`, `egfr`) | 0.1568 +/- 0.0005 | 0.5157 +/- 0.0006 |
| Logistic regression | 0.2279 +/- 0.0001 | 0.6687 +/- 0.0065 |
| Random forest | 0.2455 +/- 0.0047 | 0.6850 +/- 0.0066 |
| Calibrated random forest | 0.2312 +/- 0.0109 | 0.6745 +/- 0.0050 |
| **Histogram gradient boosting (selected)** | **0.2504 +/- 0.0020** | **0.6809 +/- 0.0029** |
| Calibrated histogram gradient boosting | 0.2283 +/- 0.0082 | 0.6683 +/- 0.0053 |

### Selected model: cross-validated performance

| Metric | Mean +/- std |
| --- | --- |
| PR-AUC | 0.2504 +/- 0.0020 |
| ROC-AUC | 0.6809 +/- 0.0029 |
| Brier score | 0.0999 +/- 0.0002 |
| Expected calibration error (ECE) | 0.0249 +/- 0.0023 |
| Sensitivity at probability >= 0.15 | 0.4627 +/- 0.0093 |
| Specificity at probability >= 0.15 | 0.7835 +/- 0.0038 |
| Precision at probability >= 0.15 | 0.2251 +/- 0.0066 |

Bootstrap 95% confidence intervals (200 resamples, repeat-0 OOF predictions):

- PR-AUC: `[0.1923, 0.3264]`
- ROC-AUC: `[0.6338, 0.7250]`
- Brier score: `[0.0877, 0.1125]`

### Risk-tier analysis (repeat-0 OOF, n=1,346)

| Tier | Probability range | n | Share | Observed CIN rate | Mean predicted risk |
| --- | --- | --- | --- | --- | --- |
| Low | `< 0.05` | 332 | 24.7% | 6.9% | 3.3% |
| Medium | `0.05 to < 0.15` | 680 | 50.5% | 9.6% | 8.9% |
| High | `>= 0.15` | 334 | 24.8% | 21.9% | 25.9% |

### Temporal validation (final holdout check, not used for tuning)

Train: `ct_date <= 2023` (859 rows, 101 positives, 11.8%).
Test: `ct_date >= 2024` (487 rows, 60 positives, 12.3%).

| Metric | Value |
| --- | --- |
| PR-AUC | 0.2255 |
| ROC-AUC | 0.6738 |
| Brier score | 0.1070 |
| ECE | 0.0356 |
| Sensitivity at >= 0.15 | 0.4000 |
| Specificity at >= 0.15 | 0.8009 |
| Precision at >= 0.15 | 0.2202 |

Temporal tier analysis:

| Tier | n | Observed CIN rate | Mean predicted risk |
| --- | --- | --- | --- |
| Low | 165 | 6.1% | 3.0% |
| Medium | 213 | 12.2% | 8.6% |
| High | 109 | 22.0% | 29.9% |

### Threshold analysis (repeat-0 OOF)

Default flag threshold remains **0.15** to align with the high risk tier.
Threshold `0.10` maximizes Youden's J but would flag 40.5% of patients. A
threshold policy should be confirmed with clinical stakeholders.

| Threshold | Flagged n (share) | Sensitivity | Specificity | Precision | Youden J |
| --- | --- | --- | --- | --- | --- |
| 0.10 | 545 (40.5%) | 65.8% | 63.0% | 19.4% | 0.288 |
| 0.15 | 334 (24.8%) | 45.3% | 78.0% | 21.9% | 0.233 |
| 0.20 | 222 (16.5%) | 34.2% | 85.9% | 24.8% | 0.201 |
| 0.25 | 141 (10.5%) | 28.0% | 91.9% | 31.9% | 0.198 |
| 0.30 | 84 (6.2%) | 19.3% | 95.5% | 36.9% | 0.148 |
| 0.35 | 52 (3.9%) | 13.0% | 97.4% | 40.4% | 0.104 |
| 0.50 | 11 (0.8%) | 2.5% | 99.4% | 36.4% | 0.019 |

### Permutation importance (final model, full dataset; scoring=average_precision)

Top features: `age` (0.2142), `baseline_scr_mg_dl` (0.1714),
`weight_to_egfr_ratio` (0.1099), `egfr` (0.1085),
`ct_type_ct_angiography` (0.0936), `weight` (0.0521), `ckd` (0.0494),
`ct_type_abdominal_pelvic_ct` (0.0369),
`ct_indication_inflammatory_surgical_abdomen` (0.0301),
`cerebrovascular_disease` (0.0119).

### Feature ablation decision

A 27-feature variant dropping the 6 `ct_indication_*` one-hot columns was
CV-favorable in the repeated nested CV experiment (`PR-AUC 0.2583` vs `0.2504`,
delta `+0.0079`; ECE `0.0232`). It was **not adopted** for `v1.0.0`: the gain
was not confirmed on the temporal holdout, and iterating feature selection on
the same CV folds risks overfitting. It is archived in `models/metrics.json`
for future validation.

## Experimental 3-class severity model

`RandomForestClassifier` (balanced class weights) predicts `no_cin`,
`cin_non_severe`, and `cin_severe` (KDIGO ratio >= 2.0), but is explicitly
marked `experimental_secondary` and only returned when
`--include-severity` is passed.

- Macro F1: `0.3825 +/- 0.0020`
- Balanced accuracy: `0.4080 +/- 0.0030`
- Confusion matrix (repeat-0 OOF, rows=true; columns=`no_cin`,
  `cin_non_severe`, `cin_severe`):
  - `no_cin`: `[931, 209, 45]`
  - `cin_non_severe`: `[77, 50, 8]`
  - `cin_severe`: `[17, 7, 2]`
- Severe CIN recall is poor (`2/26` correct); `cin_severe` has only 26 training
  cases. Do not use the severity output for clinical decisions.

## Inference input schema

The inference CSV requires these 20 columns (order does not matter):

```text
patient_id, age, sex, weight, egfr, baseline_scr_mg_dl,
diabetes, hypertension, heart_failure, ckd, coronary_artery_disease,
peripheral_vascular_disease, liver_failure, anemia, cerebrovascular_disease,
dyslipidemia, smoking_status, ct_type, ct_indication_group,
prior_kidney_transplant
```

Accepted values and ranges:

- `age`: 18-110; `weight`: 30-200; `egfr`: 0-200;
  `baseline_scr_mg_dl`: 0.1-15.
- `sex`: `1`/`2` or `male`/`female` (normalized to male/female).
- Binary columns: `Yes`/`No`, `True`/`False`, or `1`/`0`.
- `ct_type`: `Abdominal/Pelvic CT`, `Thoracic CT`, `Cranial CT`, `Other`,
  `CT Angiography`.
- `ct_indication_group`: `Infection / Sepsis`, `Other / Non-specific`,
  `Inflammatory / Surgical Abdomen`, `Vascular / Neurovascular`,
  `Malignancy / Mass`, `Trauma`.

Invalid rows are rejected with row/column issues; valid rows in the same batch
are still scored unless `--strict` is used. Output schema and usage are in
[README.md](../README.md) and exercised by
[examples/pre_ct_input.csv](../examples/pre_ct_input.csv) /
[examples/pre_ct_predictions.csv](../examples/pre_ct_predictions.csv).

## Limitations and risks

- Single retrospective dataset; no external validation.
- Temporal performance is slightly lower than cross-validated performance and
  calibration drifts (ECE 0.0356 vs 0.0249); high-tier mean predicted risk
  exceeds observed rate in the temporal holdout.
- Severe CIN is sparse (26 cases) and 3-class severity output is experimental.
- Model was trained on historical practice patterns; `contrast_volume_ml` was
  excluded due to deterministic duplication with `weight`, limiting
  contrast-dose modelling.
- Dataset excludes 13 invalid rows during cleaning and quarantines 12 weight
  anomalies; residual labelling or measurement error may remain.
- Threshold and tier cutoffs are fixed for the release (`0.05`, `0.15`) but are
  not clinically validated.

## Reproduction

Verified environment: Python 3.13.14, pandas 3.1.1, scikit-learn 1.10.0, joblib
1.6.0 (pinned in `requirements.txt`).

```powershell
python -m src.build_dataset
# confirm dataset SHA-256 = 64f3ae2113732909e7656d2575b6995a1201776343716fd5b31c24625b2d6ff6

python -m src.model
python -m src.predict --input examples/pre_ct_input.csv --output examples/pre_ct_predictions.csv --include-severity
python -m unittest discover -s tests -p "test_*.py" -v
```
