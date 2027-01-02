# CIN Risk Model Card

## Release information

| Item | Value |
| --- | --- |
| Release status | `v1.1.0-candidate` - unreleased, pending approval; frozen `v1.0.0` tag remains at `79dbb3a` |
| Feature set version | `2.0.0` |
| Modeling reference | `CA_AKI_Analysis.ipynb` |
| Primary model | `random_forest_calibrated` (sigmoid-calibrated binary random forest) |
| Experimental secondary model | `hist_gradient_boosting` (3-class severity) |
| Dataset SHA-256 | `8fa3c68158df95beb2b73d5ed07d1c89174817bcc93b6ce4d79d5b9a54de5031` |
| Artifacts | `models/best_binary_model.joblib`, `models/best_3class_model.joblib`, `models/metrics.json`, `models/release_manifest.json` |

## Intended use

- Research and decision-support prototype to estimate CIN risk from data
  available **before** contrast-enhanced CT.
- Primary output: a calibrated binary CIN probability with risk tiers and an
  optional high-risk flag for review.
- Secondary output: optional experimental 3-class severity; not for clinical
  decisions.
- Not intended as a standalone diagnostic device, treatment recommendation, or
  substitute for clinical judgement. Independent external validation is
  required before clinical deployment.

## Data summary

- Clean rows used for training: 1,359 (all corrected ETL rows retained).
- Target: provided `cin_general` label; 161 CIN positives (prevalence 11.85%).
- Date range: 2020-01-07 to 2026-01-11.
- Temporal split cutoff: `ct_date <= 2023` train (871 rows, 101 positives,
  11.60%) and `ct_date >= 2024` test (488 rows, 60 positives, 12.30%).
- Validation/ETL warnings on the cleaned data: 12 `implausible_weight` rows
  (weight below 30 kg) and 6 `kdigo_label_mismatch` rows; no rows rejected.
  The one missing post-CT creatinine value is not used in features.
- Severity classes: `no_cin` = 1,198, `cin_non_severe` = 135, `cin_severe` = 26.
- Excluded from features: all post-CT creatinine/label/outcome fields,
  `patient_id`, `ct_date`, source-row fields, and `contrast_volume_ml`
  (excluded because it is exactly `1.5 * weight` across the dataset).
- Leakage safety is enforced by `assert_leakage_safe_features` in
  `src/validate.py`.

## Features and preprocessing

`feature_set_version 2.0.0` uses the notebook's explicit 19-feature pre-CT
whitelist. Raw values are stored in `data/ml/ml_features.csv`; preprocessing is
fitted inside each model pipeline to avoid leakage across CV folds.

- Numeric (4): `age`, `weight`, `egfr`, `baseline_scr_mg_dl`.
- Binary (12): `diabetes`, `hypertension`, `heart_failure`, `ckd`,
  `coronary_artery_disease`, `peripheral_vascular_disease`, `liver_failure`,
  `anemia`, `cerebrovascular_disease`, `dyslipidemia`, `smoking_status`,
  `prior_kidney_transplant`.
- Categorical (3): `sex`, `ct_type`, `ct_indication_group`.

Preprocessing:

- Missing numeric values are median-imputed with `SimpleImputer` fitted inside
  the training fold.
- Weights below 30 kg (12 rows) are converted to missing during feature
  engineering and median-imputed by the pipeline.
- Categorical fields are encoded with
  `OneHotEncoder(handle_unknown="ignore")`.
- `StandardScaler` is used for logistic-regression pipelines only.
- The exported feature matrix has 19 columns and leaves one-hot encoding to the
  model pipeline.

## Model selection and evaluation

Evaluation used repeated nested stratified cross-validation: 5 outer folds,
2 repeats, 3 inner folds, seed 42, and 200 bootstrap resamples. Binary model
selection maximized mean PR-AUC among candidates with mean ECE `<= 0.10`.

### Binary model comparison (mean +/- std across repeated CV)

| Model | PR-AUC | ROC-AUC | Brier | ECE |
| --- | --- | --- | --- | --- |
| Prevalence baseline | 0.1178 +/- 0.0000 | 0.4970 +/- 0.0000 | 0.1044 | 0.0000 |
| Clinical baseline (`baseline_scr_mg_dl`, `egfr`) | 0.1559 +/- 0.0018 | 0.5198 +/- 0.0063 | 0.1034 | 0.0061 |
| Logistic regression | 0.2297 +/- 0.0019 | 0.6652 +/- 0.0020 | 0.2201 | 0.3348 |
| Decision tree | 0.1695 +/- 0.0216 | 0.5818 +/- 0.0272 | 0.2362 | 0.2821 |
| Random forest | 0.2281 +/- 0.0048 | 0.6690 +/- 0.0090 | 0.1853 | 0.2810 |
| **Calibrated random forest (selected)** | **0.2202 +/- 0.0051** | **0.6633 +/- 0.0088** | **0.1009** | **0.0144** |
| Histogram gradient boosting | 0.2119 +/- 0.0028 | 0.6392 +/- 0.0102 | 0.1026 | 0.0301 |
| Calibrated histogram gradient boosting | 0.2192 +/- 0.0039 | 0.6445 +/- 0.0002 | 0.1009 | 0.0132 |

Uncalibrated logistic regression, decision tree, and random forest have higher
PR-AUC/ROC-AUC than some calibrated candidates but fail the ECE gate
(`> 0.10`), so they are not eligible for the primary risk output.

Selected primary model:

```text
Pipeline(
  prep = ColumnTransformer(
    num: SimpleImputer(strategy="median")
    bin: passthrough
    cat: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
  ),
  clf = CalibratedClassifierCV(
    RandomForestClassifier(
      n_estimators=100, min_samples_leaf=1, max_depth=10,
      min_samples_split=30, class_weight="balanced", random_state=42
    ),
    method="sigmoid", cv=3
  )
)
```

The notebook reference settings were used for the compared model families:
logistic regression with `alpha=10.0` (equivalent to `C=0.1`) and
`class_weight="balanced"`, a decision tree with `max_depth=10`,
`min_samples_leaf=10`, `class_weight="balanced"`, and a random forest with
300 trees, `max_depth=10`, `min_samples_split=30`,
`class_weight="balanced"`.

### Selected model: cross-validated performance

| Metric | Mean +/- std |
| --- | --- |
| PR-AUC | 0.2202 +/- 0.0051 |
| ROC-AUC | 0.6633 +/- 0.0088 |
| Brier score | 0.1009 +/- 0.0002 |
| Expected calibration error (ECE) | 0.0144 +/- 0.0003 |
| Sensitivity at probability >= 0.15 | 0.4006 +/- 0.0093 |
| Specificity at probability >= 0.15 | 0.8172 +/- 0.0083 |
| Precision at probability >= 0.15 | 0.2279 +/- 0.0121 |

Bootstrap 95% confidence intervals (200 resamples, repeat-0 OOF predictions):

- PR-AUC: `[0.1883, 0.3052]`
- ROC-AUC: `[0.6311, 0.7191]`
- Brier score: `[0.0884, 0.1142]`

### Risk-tier analysis (repeat-0 OOF, n=1,359)

| Tier | Probability range | n | Share | Observed CIN rate | Mean predicted risk |
| --- | --- | --- | --- | --- | --- |
| Low | `< 0.05` | 30 | 2.2% | 10.0% | 4.2% |
| Medium | `0.05 to < 0.15` | 1,054 | 77.6% | 8.7% | 10.3% |
| High | `>= 0.15` | 275 | 20.2% | 24.0% | 18.3% |

The low-risk tier contains only 30 patients, so its observed rate is unstable.

### Temporal validation (final holdout check, not used for tuning)

Train: `ct_date <= 2023` (871 rows, 101 positives, 11.60%).
Test: `ct_date >= 2024` (488 rows, 60 positives, 12.30%).

| Metric | Value |
| --- | --- |
| PR-AUC | 0.2789 |
| ROC-AUC | 0.6720 |
| Brier score | 0.1042 |
| ECE | 0.0186 |
| Sensitivity at >= 0.15 | 0.3833 |
| Specificity at >= 0.15 | 0.8668 |
| Precision at >= 0.15 | 0.2875 |

Temporal tier analysis:

| Tier | n | Observed CIN rate | Mean predicted risk |
| --- | --- | --- | --- |
| Low | 3 | 0.0% | 4.8% |
| Medium | 405 | 9.1% | 10.4% |
| High | 80 | 28.8% | 16.8% |

### Threshold analysis (repeat-0 OOF)

Default flag threshold remains **0.15**; it aligns with the high-risk tier and
maximizes Youden's J on the evaluated grid. A threshold policy should be
confirmed with clinical stakeholders.

| Threshold | Flagged n (share) | Sensitivity | Specificity | Precision | Youden J |
| --- | --- | --- | --- | --- | --- |
| 0.10 | 843 (62.0%) | 80.7% | 40.5% | 15.4% | 0.212 |
| 0.15 | 275 (20.2%) | 41.0% | 82.6% | 24.0% | 0.235 |
| 0.20 | 64 (4.7%) | 12.4% | 96.3% | 31.3% | 0.087 |
| 0.25 | 5 (0.4%) | 1.9% | 99.8% | 60.0% | 0.017 |
| 0.30 | 0 (0.0%) | 0.0% | 100.0% | 0.0% | 0.000 |
| 0.35 | 0 (0.0%) | 0.0% | 100.0% | 0.0% | 0.000 |
| 0.50 | 0 (0.0%) | 0.0% | 100.0% | 0.0% | 0.000 |

### Explainability

Final-model permutation importance (full dataset, scoring = ROC-AUC drop,
10 repeats; top 10):

| Feature | Mean ROC-AUC drop +/- std |
| --- | --- |
| `age` | 0.0901 +/- 0.0055 |
| `baseline_scr_mg_dl` | 0.0651 +/- 0.0067 |
| `ct_indication_group` | 0.0596 +/- 0.0073 |
| `ct_type` | 0.0478 +/- 0.0060 |
| `egfr` | 0.0431 +/- 0.0060 |
| `weight` | 0.0382 +/- 0.0043 |
| `coronary_artery_disease` | 0.0214 +/- 0.0045 |
| `hypertension` | 0.0209 +/- 0.0035 |
| `sex` | 0.0189 +/- 0.0020 |
| `diabetes` | 0.0082 +/- 0.0015 |

Notebook reference explainability models were also fitted on the full dataset
and stored in `models/metrics.json`:

- Logistic regression (`alpha=10.0`, `class_weight="balanced"`, scaled):
  strongest positive standardized coefficients were `egfr` (0.5565; odds ratio
  1.7445), `ckd` (0.5374; 1.7116), `age` (0.5212; 1.6840),
  `coronary_artery_disease` (0.4549; 1.5760), and
  `ct_type=CT Angiography` (0.4156; 1.5153); `ct_indication_group=Inflammatory /
  Surgical Abdomen` was negative (-0.4983; odds ratio 0.6076).
- Random-forest impurity importance: `age` (0.1846),
  `baseline_scr_mg_dl` (0.1608), `egfr` (0.1543), `weight` (0.0781), and
  `coronary_artery_disease` (0.0508) were highest.

These associations are descriptive, not causal, and coefficients reflect the
specific reference model settings.

### Feature ablation decision

An 18-feature variant dropping `ct_indication_group` was CV-favorable in the
ablation experiment (PR-AUC `0.2263` vs `0.2202`, delta `+0.0062`; ECE `0.0141`
vs `0.0144`, delta `-0.0003`). It was **not adopted** for this candidate: the
19-feature notebook whitelist is retained to avoid iterative CV-based feature
selection on the same folds. The experiment is archived in
`models/metrics.json`.

## Experimental 3-class severity model

The severity model predicts `no_cin`, `cin_non_severe`, and `cin_severe`
(KDIGO creatinine ratio >= 2.0). It is explicitly marked
`experimental_secondary` and only returned when `--include-severity` is passed.
The selected candidate is a balanced histogram gradient boosting classifier.

| Model | Macro F1 | Balanced accuracy |
| --- | --- | --- |
| Majority baseline | 0.3123 +/- 0.0000 | 0.3333 +/- 0.0000 |
| Logistic regression | 0.3258 +/- 0.0046 | 0.4204 +/- 0.0032 |
| Random forest | 0.3654 +/- 0.0030 | 0.4237 +/- 0.0075 |
| **Histogram gradient boosting (selected)** | **0.3800 +/- 0.0073** | **0.4102 +/- 0.0108** |

- Accuracy: `0.7318`.
- Mean recall across repeats: `no_cin 0.7871`, `cin_non_severe 0.3667`,
  `cin_severe 0.0769`.
- Confusion matrix (repeat-0 OOF, rows = true; columns = `no_cin`,
  `cin_non_severe`, `cin_severe`):
  - `no_cin`: `[949, 198, 51]`
  - `cin_non_severe`: `[78, 48, 9]`
  - `cin_severe`: `[16, 7, 3]`
- Severe CIN recall is poor (`3/26` correct in repeat 0; mean recall `7.7%`);
  `cin_severe` has only 26 training cases. Do not use the severity output for
  clinical decisions.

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

- `age`: 18-110; `egfr`: 0-200; `baseline_scr_mg_dl`: 0.1-15.
- `weight`: blank or 0 < weight <= 200. Blank values are converted to missing
  and median-imputed by the model pipeline. Values below 30 kg are accepted
  with an `implausible_weight` warning, converted to missing, and median-imputed;
  values <= 0 or > 200 are rejected.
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
- Temporal discrimination is similar to CV, but calibration and tier
  proportions shift (especially the very small low-risk tier); performance
  estimates remain uncertain.
- Calibration selection used repeated CV; risk estimates have not been
  recalibrated for a prospective population.
- Severe CIN is sparse (26 cases) and 3-class severity performance is poor;
  severity output is experimental only.
- Model was trained on historical practice patterns; `contrast_volume_ml` was
  excluded due to deterministic duplication with `weight`, limiting
  contrast-dose modelling.
- The corrected ETL retains 12 implausible-weight rows and 6 KDIGO label
  mismatches as warnings; residual labelling or measurement error may remain.
- Threshold and tier cutoffs are fixed for the candidate (`0.05`, `0.15`) but
  are not clinically validated.

## Reproduction

Verified environment: Python 3.13.14, pandas 3.1.1, scikit-learn 1.10.0, joblib
1.6.0 (pinned in `requirements.txt`).

```powershell
python -m src.build_dataset
# confirm dataset SHA-256 = 8fa3c68158df95beb2b73d5ed07d1c89174817bcc93b6ce4d79d5b9a54de5031

python -m src.model
python -m src.predict --input examples/pre_ct_input.csv --output examples/pre_ct_predictions.csv --include-severity
python -m unittest discover -s tests -p "test_*.py" -v
```

Current verification: **73 tests passing**.
