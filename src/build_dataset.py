import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from src.validate import (
    ValidationError,
    assert_leakage_safe_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "transformed" / "cin_data_clean.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "ml"

FEATURE_SET_VERSION = "1.0.0"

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

EGFR_STAGES = ["G1", "G2", "G3a", "G3b", "G4", "G5"]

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

COMORBIDITY_COUNT_COLUMNS = [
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
]

REQUIRED_CLEAN_COLUMNS = [
    "patient_id",
    "age",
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

TARGET_COLUMN = "target_cin"
SEVERITY_COLUMN = "severity_label"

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
    "source_sheet",
])

RISK_TIER_THRESHOLDS = {
    "low_upper": 0.05,
    "medium_upper": 0.15,
}


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def validate_clean_schema(data):
    missing = [column for column in REQUIRED_CLEAN_COLUMNS if column not in data.columns]
    if missing:
        raise ValidationError(
            "Missing required clean columns: " + ", ".join(missing)
        )
    if len(data) == 0:
        raise ValidationError("Dataset contains no rows")
    return True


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


def egfr_stage(data):
    egfr = data["egfr"]
    result = pd.Series("G1", index=data.index, dtype="object")
    result = result.mask(egfr < 90, "G2")
    result = result.mask(egfr < 60, "G3a")
    result = result.mask(egfr < 45, "G3b")
    result = result.mask(egfr < 30, "G4")
    result = result.mask(egfr < 15, "G5")
    return result


def engineer_features(data):
    features = pd.DataFrame(index=data.index)

    features["age"] = data["age"].astype(float)
    features["weight"] = data["weight"].astype(float)
    features["egfr"] = data["egfr"].astype(float)
    features["baseline_scr_mg_dl"] = data["baseline_scr_mg_dl"].astype(float)

    for column in BINARY_FEATURES:
        features[column] = data[column].astype(bool).astype(int)

    features["comorbidity_count"] = (
        data[COMORBIDITY_COUNT_COLUMNS]
        .astype(bool)
        .sum(axis=1)
        .astype(float)
    )
    features["weight_to_egfr_ratio"] = data["weight"] / data["egfr"]
    features["egfr_below_60"] = (data["egfr"] < 60).astype(int)
    features["baseline_scr_ge_1_3"] = (
        data["baseline_scr_mg_dl"] >= 1.3
    ).astype(int)
    features["age_ge_65"] = (data["age"] >= 65).astype(int)

    features["sex_male"] = (data["sex"] == "male").astype(int)

    for ct_type in CT_TYPES:
        features[f"ct_type_{_slug(ct_type)}"] = (
            data["ct_type"] == ct_type
        ).astype(int)

    for indication in CT_INDICATION_GROUPS:
        features[f"ct_indication_{_slug(indication)}"] = (
            data["ct_indication_group"] == indication
        ).astype(int)

    stage = egfr_stage(data)
    for stage_name in EGFR_STAGES:
        features[f"egfr_stage_{_slug(stage_name)}"] = (
            stage == stage_name
        ).astype(int)

    features = features.astype(float)
    assert_leakage_safe_features(features.columns)
    return features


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

    metadata = build_manifest(clean_df, features, target, severity)
    return {
        "features": features,
        "target_cin": target,
        "severity_label": severity,
        "patient_id": patient_id,
        "metadata": metadata,
    }


def build_manifest(clean_df, features, target, severity):
    counts = severity.value_counts().to_dict()
    payload = {
        "feature_set_version": FEATURE_SET_VERSION,
        "rows": int(len(features)),
        "feature_count": int(len(features.columns)),
        "feature_columns": list(features.columns),
        "excluded_from_features": EXCLUDED_FROM_FEATURES,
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
