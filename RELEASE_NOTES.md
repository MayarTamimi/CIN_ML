# Release Notes

## v1.0.0 — 2027-01-01 — Frozen CIN model and inference release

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
