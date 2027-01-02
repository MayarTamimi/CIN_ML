# CIN Data Pipeline

End-to-end data pipeline and leakage-safe machine-learning workflow for
predicting contrast-induced nephropathy (CIN) risk from pre-CT clinical data.

The project extracts a raw Excel workbook, validates and transforms records,
loads raw/clean/quality-issue records into Supabase, exports a leakage-safe ML
dataset, and provides a pre-CT risk inference CLI.

> **Important:** This is a retrospective research / decision-support prototype.
> It is not a medical device, has not been externally validated, and must not
> replace clinical judgement. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Current model status

- Working candidate: **`v1.1.0-candidate`** (unreleased, pending approval).
  The frozen `v1.0.0` tag remains at `79dbb3a`.
- Model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- Modeling reference: `CA_AKI_Analysis.ipynb`
- Feature set version: **`2.0.0`** (19 pre-CT features from the notebook
  whitelist; preprocessing is fitted inside each model pipeline)
- Primary model: `random_forest_calibrated` (sigmoid-calibrated random forest)
  predicting CIN (`cin_general`)
- Experimental secondary model: `hist_gradient_boosting` (3-class severity)
- Risk tiers: low `<5%`, medium `5% to <15%`, high `>=15%`
- Default high-risk flag threshold: `0.15`
- Artifacts:
  - `models/best_binary_model.joblib`
  - `models/best_3class_model.joblib` (experimental secondary output)
  - `models/metrics.json`
  - `models/release_manifest.json` (`status: pending_approval`)
- Dataset: 1,359 clean rows, 161 CIN positives, 19 features; dataset SHA-256
  `8fa3c68158df95beb2b73d5ed07d1c89174817bcc93b6ce4d79d5b9a54de5031`

## Setup

```powershell
python -m pip install -r requirements.txt
```

For Supabase pipeline runs, copy `.env.example` to `.env` and set:

```text
SUPABASE_URL=...
SUPABASE_SECRET_KEY=...
SUPABASE_BUCKET=...
```

`.env`, raw/extracted data, and `data/ml/` are intentionally ignored by git;
model artifacts under `models/` are tracked for review.

## Commands

### Full pipeline (Supabase load + ML export)

```powershell
python -m src.pipeline
# options: --batch-id <id> --skip-upload --skip-ml-export
```

### Build the leakage-safe ML dataset

```powershell
python -m src.build_dataset
```

Writes ignored `data/ml/ml_features.csv`, `data/ml/ml_targets.csv`, and
`data/ml/dataset_manifest.json`.

### Train/evaluate models and refresh model artifacts

```powershell
python -m src.model
```

This runs repeated stratified nested cross-validation, temporal validation,
bootstrap intervals, threshold analysis, risk-tier analysis, permutation
importance, and a feature ablation experiment. It writes
`models/best_binary_model.joblib`, `models/best_3class_model.joblib`, and
`models/metrics.json`.

### Score new pre-CT patient records

```powershell
python -m src.predict `
  --input examples/pre_ct_input.csv `
  --output examples/pre_ct_predictions.csv `
  --include-severity
```

Useful options:

- `--strict`: reject the whole batch if any row fails validation.
- `--issues-output issues.csv`: save row-level validation issues.
- `--flag-threshold 0.15`: override the default high-risk flag cutoff.
- `--binary-artifact`: override the default binary model artifact.
- `--severity-artifact`: override the default experimental 3-class artifact.

Input must be a CSV with the 20 pre-CT columns listed in
[docs/MODEL_CARD.md](docs/MODEL_CARD.md). `sex` accepts `1`/`2` or
`male`/`female`; binary fields accept `Yes`/`No`, `True`/`False`, or `1`/`0`.
Weights below 30 kg are accepted with a warning and treated as missing, then
median-imputed by the model pipeline. Blank weight is also accepted and
median-imputed.

Output columns for the primary model:

```text
patient_id, cin_probability, risk_tier, high_risk_flag,
flag_threshold, model_name, feature_set_version
```

With `--include-severity`, an optional `experimental_severity` column is added.

### Run the simple web frontend

```powershell
python -m src.frontend
# open http://127.0.0.1:8000
```

The frontend provides two modes:

- **Single patient**: enter the pre-CT fields in a form and predict one patient.
- **Excel / CSV upload**: upload an `.xlsx` or `.csv` file with one patient per
  row, or download the Excel template from the page.

Results are shown in the browser and printed to the server terminal. You can
also print the results page with the browser's print button. The public page
shows patient predictions only; model metadata and the experimental 3-class
severity option are available in the local admin view:

```text
http://127.0.0.1:8000/admin
```

The admin view is local-only and has no authentication; add access control
before exposing the server beyond `127.0.0.1`.

### Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Current verification: **73 tests passing**.

## Project layout

```text
CA_AKI_Analysis.ipynb Reference notebook for feature whitelist, preprocessing,
                      model families, and explainability
src/extract.py        Extract raw Excel rows
src/validate.py       Schema, range, domain, leakage-safety and pre-CT validation
src/transform.py      Clean/transform records and derive post-CT audit fields
src/register_batch.py Supabase batch registration
src/upload_source.py  Upload source workbook to Supabase storage
src/load.py           Load raw, clean, and quality-issue rows into Supabase
src/build_dataset.py  Leakage-safe pre-CT feature engineering and dataset export
src/model.py          Model comparison, calibration, temporal validation, metrics
src/predict.py        Pre-CT inference module and CLI
src/frontend.py       Simple web frontend/API server for single-patient or file scoring
frontend/index.html   Frontend page (public scoring view + /admin mode)
src/pipeline.py       Orchestrates Extract/Transform/Load and ML export
sql/                  Supabase table creation SQL
scripts/              Connection/storage diagnostic scripts
tests/                Unit, integration-style, and smoke tests
models/               Model artifacts, metrics, and release manifest
docs/MODEL_CARD.md    Model card and input schema
examples/             Synthetic pre-CT inputs and example predictions
```
