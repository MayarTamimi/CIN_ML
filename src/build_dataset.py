import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.validate import (
    ValidationError,
    assert_leakage_safe_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "transformed" / "cin_data_clean.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "ml"

FEATURE_SET_VERSION = "2.0.0"

CT_TYPES = [
    "Abdominal/Pelvic CT",
    "Thoracic CT",
    "Cranial CT",
    "Other",
    "CT Angiography",
]

CT_INDICATION_GROUPS = [
    "Infection / Sepsis",
    "Other / Non-specific",
    "Inflammatory / Surgical Abdomen",
    "Vascular / Neurovascular",
    "Malignancy / Mass",
    "Trauma",
]

BINARY_FEATURES = [
    "diabetes",
    "hypertension",
    "heart_failure",
    "ckd",
    "coronary_artery_disease",
    "peripheral_vascular_disease",
    "liver_failure",
    "anemia",
    "cerebrovascular_disease",
    "dyslipidemia",
    "smoking_status",
    "prior_kidney_transplant",
]

NUMERIC_FEATURES = ["age", "weight", "egfr", "baseline_scr_mg_dl"]
CATEGORICAL_FEATURES = ["sex", "ct_type", "ct_indication_group"]

# 19-feature pre-CT whitelist from CA_AKI_Analysis.ipynb.
FEATURE_COLUMNS = [
    "age",
    "sex",
    "weight",
    "egfr",
    "baseline_scr_mg_dl",
    *BINARY_FEATURES,
    "ct_type",
    "ct_indication_group",
]

REQUIRED_CLEAN_COLUMNS = [
    "patient_id",
    "age",
    "ct_date",
    "sex",
    "weight",
    "egfr",
    "baseline_scr_mg_dl",
    "peak_creatinine_24_96h",
    "ct_type",
    "ct_indication_group",
    "cin_general",
    *BINARY_FEATURES,
]

PRE_CT_INPUT_COLUMNS = ["patient_id", *FEATURE_COLUMNS]

MIN_PLAUSIBLE_WEIGHT_KG = 30

TARGET_COLUMN = "target_cin"
SEVERITY_COLUMN = "severity_label"
TEMPORAL_CUTOFF_YEAR = 2023

SEX_INPUT_MAP = {
    "1": "male",
    "2": "female",
    "male": "male",
    "female": "female",
}

YES_NO_INPUT_MAP = {
    "yes": True,
    "no": False,
    "true": True,
    "false": False,
    "1": True,
    "0": False,
    "1.0": True,
    "0.0": False,
}

_CT_TYPE_LOOKUP = {value.lower(): value for value in CT_TYPES}
_CT_INDICATION_LOOKUP = {
    value.lower(): value for value in CT_INDICATION_GROUPS
}

SEVERITY_CLASSES = ["no_cin", "cin_non_severe", "cin_severe"]

KDIGO_STAGE_THRESHOLDS = {
    "stage2_ratio": 2.0,
    "stage3_ratio": 3.0,
    "stage1_ratio": 1.5,
    "stage1_delta": 0.3,
}

EXCLUDED_FROM_FEATURES = sorted([
    "patient_id",
    "source_row_number",
    "ct_date",
    "earliest_post_ct_creatinine",
    "peak_creatinine_24_96h",
    "discharge_scr_mg_dl",
    "creatinine_delta",
    "creatinine_ratio",
    "derived_cin",
    "cin_label_agreement",
    "kdigo_label_agreement",
    "cin_general",
    "kdigo_aki",
    "pc_aki_manual",
    "persistent_renal_dysfunction_day30",
    "death_within_30_days",
    "new_rrt_dialysis_within_30_days",
    "make30",
    "contrast_volume_ml",
])

RISK_TIER_THRESHOLDS = {
    "low_upper": 0.05,
    "medium_upper": 0.15,
}


def validate_clean_schema(data):
    missing = [column for column in REQUIRED_CLEAN_COLUMNS if column not in data.columns]
    if missing:
        raise ValidationError(
            "Missing required clean columns: " + ", ".join(missing)
        )
    if len(data) == 0:
        raise ValidationError("Dataset contains no rows")
    return True


def _normalize_sex_value(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value).is_integer():
            key = str(int(value))
        else:
            key = str(value).strip().lower()
    else:
        key = str(value).strip().lower()
    return SEX_INPUT_MAP.get(key, key)


def normalize_pre_ct_input(data):
    frame = data.copy()
    frame["patient_id"] = frame["patient_id"].astype(str)
    frame["sex"] = frame["sex"].map(_normalize_sex_value)
    for column in ["age", "weight", "egfr", "baseline_scr_mg_dl"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in BINARY_FEATURES:
        frame[column] = (
            frame[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(YES_NO_INPUT_MAP)
            .astype("boolean")
        )
    frame["ct_type"] = (
        frame["ct_type"].astype("string").str.strip()
        .map(lambda value: _CT_TYPE_LOOKUP.get(str(value).lower(), value))
    )
    frame["ct_indication_group"] = (
        frame["ct_indication_group"].astype("string").str.strip()
        .map(lambda value: _CT_INDICATION_LOOKUP.get(str(value).lower(), value))
    )
    return frame


def compute_kdigo_stage(data):
    ratio = data["peak_creatinine_24_96h"] / data["baseline_scr_mg_dl"]
    delta = data["peak_creatinine_24_96h"] - data["baseline_scr_mg_dl"]
    stage = pd.Series(0, index=data.index, dtype="int64")
    stage = stage.mask(
        (ratio >= KDIGO_STAGE_THRESHOLDS["stage1_ratio"])
        | (delta >= KDIGO_STAGE_THRESHOLDS["stage1_delta"]),
        1,
    )
    stage = stage.mask(ratio >= KDIGO_STAGE_THRESHOLDS["stage2_ratio"], 2)
    stage = stage.mask(ratio >= KDIGO_STAGE_THRESHOLDS["stage3_ratio"], 3)
    return stage


def compute_severity_label(data):
    stage = compute_kdigo_stage(data)
    cin = data["cin_general"].astype(bool)
    severity = pd.Series("no_cin", index=data.index, dtype="object")
    severity = severity.mask(cin, "cin_non_severe")
    severity = severity.mask(cin & (stage >= 2), "cin_severe")
    return severity


def engineer_features(data):
    features = pd.DataFrame(index=data.index)

    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(data[column], errors="coerce").astype(float)

    implausible_weight = features["weight"] < MIN_PLAUSIBLE_WEIGHT_KG
    features.loc[implausible_weight, "weight"] = float("nan")

    for column in BINARY_FEATURES:
        features[column] = data[column].astype(bool).astype(int)

    for column in CATEGORICAL_FEATURES:
        features[column] = data[column].astype(str)

    features = features[FEATURE_COLUMNS]
    assert_leakage_safe_features(features.columns)
    return features


def temporal_train_mask(ct_date, cutoff_year=TEMPORAL_CUTOFF_YEAR):
    dates = pd.to_datetime(ct_date)
    return dates.dt.year <= cutoff_year


def build_ml_dataset(clean_df=None, input_file=INPUT_FILE):
    if clean_df is None:
        if not input_file.exists():
            raise FileNotFoundError(input_file)
        clean_df = pd.read_csv(input_file)

    validate_clean_schema(clean_df)
    data = clean_df.reset_index(drop=True)

    features = engineer_features(data)
    target = data["cin_general"].astype(bool).astype(int)
    target.name = TARGET_COLUMN
    severity = compute_severity_label(data)
    severity.name = SEVERITY_COLUMN
    patient_id = data["patient_id"].astype(str)
    patient_id.name = "patient_id"
    ct_date = pd.to_datetime(data["ct_date"])
    ct_date.name = "ct_date"

    metadata = build_manifest(data, features, target, severity)
    return {
        "features": features,
        "target_cin": target,
        "severity_label": severity,
        "patient_id": patient_id,
        "ct_date": ct_date,
        "metadata": metadata,
    }


def build_manifest(clean_df, features, target, severity):
    counts = severity.value_counts().to_dict()
    dates = pd.to_datetime(clean_df["ct_date"])
    train_mask = temporal_train_mask(dates)
    test_mask = ~train_mask
    payload = {
        "feature_set_version": FEATURE_SET_VERSION,
        "feature_policy": (
            "Explicit 19-feature pre-CT whitelist from "
            "CA_AKI_Analysis.ipynb"
        ),
        "rows": int(len(features)),
        "feature_count": int(len(features.columns)),
        "feature_columns": list(features.columns),
        "excluded_from_features": EXCLUDED_FROM_FEATURES,
        "preprocessing": {
            "numeric_features": NUMERIC_FEATURES,
            "binary_features": BINARY_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_imputer": "median fitted inside model pipeline per fold",
            "categorical_encoder": (
                "OneHotEncoder(handle_unknown='ignore') fitted inside "
                "model pipeline per fold"
            ),
            "scaling": "StandardScaler for logistic_regression only",
            "min_plausible_weight_kg": MIN_PLAUSIBLE_WEIGHT_KG,
            "weight_rule": (
                "weights below 30 kg are set to missing and median-imputed "
                "inside the model pipeline"
            ),
            "implausible_weight_count": int(
                (pd.to_numeric(clean_df["weight"], errors="coerce") < MIN_PLAUSIBLE_WEIGHT_KG).sum()
            ),
        },
        "date_range": {
            "min": dates.min().strftime("%Y-%m-%d"),
            "max": dates.max().strftime("%Y-%m-%d"),
        },
        "target": {
            "column": TARGET_COLUMN,
            "source": "cin_general",
            "definition": "Provided CIN label (CIN vs No CIN)",
            "positives": int(target.sum()),
            "prevalence": round(float(target.mean()), 6),
        },
        "severity": {
            "column": SEVERITY_COLUMN,
            "classes": SEVERITY_CLASSES,
            "definition": (
                "no_cin if cin_general is false; cin_severe if KDIGO "
                "creatinine ratio >= 2.0; otherwise cin_non_severe "
                "(including CIN positives without KDIGO elevation)"
            ),
            "thresholds": KDIGO_STAGE_THRESHOLDS,
            "counts": {name: int(counts.get(name, 0)) for name in SEVERITY_CLASSES},
        },
        "risk_tiers": {
            "low": "< 5%",
            "medium": "5% to < 15%",
            "high": ">= 15%",
            "thresholds": RISK_TIER_THRESHOLDS,
        },
        "temporal_validation": {
            "cutoff_year": TEMPORAL_CUTOFF_YEAR,
            "train_rows": int(train_mask.sum()),
            "train_positives": int(target[train_mask.values].sum()),
            "test_rows": int(test_mask.sum()),
            "test_positives": int(target[test_mask.values].sum()),
        },
    }
    return payload


def _hash_dataset(features, targets):
    feature_bytes = features.to_csv(index=False).encode("utf-8")
    target_bytes = targets.to_csv(index=False).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(feature_bytes)
    digest.update(target_bytes)
    return digest.hexdigest()


def save_ml_dataset(dataset, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = dataset["features"]
    targets = pd.DataFrame({
        "patient_id": dataset["patient_id"],
        TARGET_COLUMN: dataset["target_cin"],
        SEVERITY_COLUMN: dataset["severity_label"],
        "ct_date": pd.to_datetime(dataset["ct_date"]).dt.strftime("%Y-%m-%d"),
    })

    features_file = output_dir / "ml_features.csv"
    targets_file = output_dir / "ml_targets.csv"
    manifest_file = output_dir / "dataset_manifest.json"

    features.to_csv(features_file, index=False)
    targets.to_csv(targets_file, index=False)

    manifest = dict(dataset["metadata"])
    manifest["dataset_sha256"] = _hash_dataset(features, targets)
    manifest_file.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return {
        "features_file": str(features_file),
        "targets_file": str(targets_file),
        "manifest_file": str(manifest_file),
        "dataset_sha256": manifest["dataset_sha256"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for ml_features.csv, ml_targets.csv and manifest",
    )
    args = parser.parse_args()

    dataset = build_ml_dataset()
    result = save_ml_dataset(dataset, args.output_dir)
    metadata = dataset["metadata"]

    print("ML dataset built successfully!")
    print("Rows:", metadata["rows"])
    print("Features:", metadata["feature_count"])
    print("CIN positives:", metadata["target"]["positives"])
    print("Prevalence:", metadata["target"]["prevalence"])
    print("Severity counts:", metadata["severity"]["counts"])
    print("Dataset SHA-256:", result["dataset_sha256"])
    print("Output directory:", args.output_dir)


if __name__ == "__main__":
    main()
