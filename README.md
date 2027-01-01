# CIN Data Pipeline

End-to-end data pipeline and leakage-safe machine-learning workflow for
predicting contrast-induced nephropathy (CIN) risk from pre-CT clinical data.

The project extracts a raw Excel workbook, validates and transforms records,
loads raw/clean/quality-issue records into Supabase, exports a leakage-safe ML
dataset, and provides a frozen risk model with a pre-CT inference CLI.

> **Important:** This is a retrospective research / decision-support prototype.
> It is not a medical device, has not been externally validated, and must not
> replace clinical judgement. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Current release

- Release: **`v1.0.0`** — see [RELEASE_NOTES.md](RELEASE_NOTES.md)
- Model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- Feature set version: **`1.1.0`** (33 pre-CT features)
- Primary model: `hist_gradient_boosting`, predicting CIN (`cin_general`)
- Risk tiers: low `<5%`, medium `5% to <15%`, high `>=15%`
- Default high-risk flag threshold: `0.15`
- Frozen artifacts:
  - `models/best_binary_model.joblib`
  - `models/best_3class_model.joblib` (experimental secondary output)
  - `models/metrics.json`
  - `models/release_manifest.json`
- Dataset: 1,346 clean rows, 161 CIN positives; dataset SHA-256
  `64f3ae2113732909e7656d2575b6995a1201776343716fd5b31c24625b2d6ff6`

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
the frozen model release artifacts under `models/` are tracked.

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

### Train/evaluate models and refresh release artifacts

```powershell
python -m src.model
```

This runs nested repeated cross-validation, temporal validation, bootstrap
intervals, threshold analysis, permutation importance, and a feature ablation
experiment. It writes `models/best_binary_model.joblib`,
`models/best_3class_model.joblib`, and `models/metrics.json`.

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

Output columns for the primary model:

```text
patient_id, cin_probability, risk_tier, high_risk_flag,
flag_threshold, model_name, feature_set_version
```

With `--include-severity`, an optional `experimental_severity` column is added.

### Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Release verification: **53 tests passing**.

## Project layout

```text
src/extract.py        Extract raw Excel rows
src/validate.py       Schema, range, domain, leakage-safety and pre-CT validation
src/transform.py      Clean/transform records and derive post-CT audit fields
src/register_batch.py Supabase batch registration
src/upload_source.py  Upload source workbook to Supabase storage
src/load.py           Load raw, clean, and quality-issue rows into Supabase
src/build_dataset.py  Leakage-safe pre-CT feature engineering and dataset export
src/model.py          Model comparison, calibration, temporal validation, metrics
src/predict.py        Pre-CT inference module and CLI
src/pipeline.py       Orchestrates Extract/Transform/Load and ML export
sql/                  Supabase table creation SQL
tests/                Unit, integration-style, and smoke tests
models/               Frozen release artifacts and metrics (tracked for v1.0.0)
docs/MODEL_CARD.md    Model card and input schema
examples/             Synthetic pre-CT input and example predictions
```
