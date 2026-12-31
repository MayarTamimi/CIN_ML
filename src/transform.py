from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "extracted" / "cin_data.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "transformed" / "cin_data_clean.csv"
SOURCE_SHEET = "Sheet1"

BINARY_COLUMNS = [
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
    "persistent_renal_dysfunction_day30",
    "death_within_30_days",
    "new_rrt_dialysis_within_30_days",
    "make30",
    "pc_aki_manual",
]

NUMERIC_COLUMNS = [
    "weight",
    "egfr",
    "contrast_volume_ml",
    "baseline_scr_mg_dl",
    "earliest_post_ct_creatinine",
    "peak_creatinine_24_96h",
    "discharge_scr_mg_dl",
]

YES_NO_MAP = {
    "yes": True,
    "no": False,
}

SEX_MAP = {
    1: "male",
    2: "female",
}

CIN_MAP = {
    "cin": True,
    "no cin": False,
}

KDIGO_MAP = {
    "aki": True,
    "no aki": False,
}

KEY_COLUMNS = [
    "age", "sex", "weight", "egfr", "baseline_scr_mg_dl"
    ]

ISSUE_COLUMNS = [
    "source_sheet",
    "source_row_number",
    "source_id",
    "column_name",
    "issue_code",
    "issue_message",
    "severity",
    "raw_value",
]

CIN_DELTA_THRESHOLD = 0.5
CIN_RATIO_THRESHOLD = 1.25
KDIGO_DELTA_THRESHOLD = 0.3
KDIGO_RATIO_THRESHOLD = 1.5

MIN_PLAUSIBLE_WEIGHT_KG = 30


def load_extracted(input_file=INPUT_FILE):
    if not input_file.exists():
        raise FileNotFoundError(input_file)
    return pd.read_csv(input_file)


def add_source_metadata(data):
    data = data.copy()
    data.insert(0, "source_row_number", range(2, len(data) + 2))
    return data


def normalize_binary_columns(data):
    for column in BINARY_COLUMNS:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(YES_NO_MAP)
            .astype("boolean")
        )
    return data


def normalize_clinical_labels(data):
    data["cin_general"] = (
        data["cin_general_criteria"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(CIN_MAP)
        .astype("boolean")
    )
    data["kdigo_aki"] = (
        data["kdigo_criteria"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(KDIGO_MAP)
        .astype("boolean")
    )
    return data.drop(columns=["cin_general_criteria", "kdigo_criteria"])


def map_sex(data):
    data["sex"] = data["sex"].map(SEX_MAP)
    return data


def cast_types(data):
    data["patient_id"] = data["patient_id"].astype(str)
    data["age"] = data["age"].astype(int)
    data["ct_date"] = pd.to_datetime(data["ct_date"])
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def derive_features(data):
    data["creatinine_delta"] = (
        data["peak_creatinine_24_96h"] - data["baseline_scr_mg_dl"]
    )
    data["creatinine_ratio"] = (
        data["peak_creatinine_24_96h"] / data["baseline_scr_mg_dl"]
    )
    data["derived_cin"] = (
        (data["creatinine_delta"] >= CIN_DELTA_THRESHOLD)
        | (data["creatinine_ratio"] >= CIN_RATIO_THRESHOLD)
    )
    derived_kdigo = (
        (data["creatinine_delta"] >= KDIGO_DELTA_THRESHOLD)
        | (data["creatinine_ratio"] >= KDIGO_RATIO_THRESHOLD)
    )

    data["cin_label_agreement"] = data["derived_cin"] == data["cin_general"]
    data["kdigo_label_agreement"] = derived_kdigo == data["kdigo_aki"]
    return data


def build_missing_issues(rejected):
    issues = []
    for _, row in rejected.iterrows():
        for column in KEY_COLUMNS:
            if pd.isna(row[column]):
                issues.append({
                    "source_sheet": SOURCE_SHEET,
                    "source_row_number": int(row["source_row_number"]),
                    "source_id": str(row["patient_id"]),
                    "column_name": column,
                    "issue_code": "missing_value",
                    "issue_message": f"Missing required value in {column}",
                    "severity": "error",
                    "raw_value": None,
                })
    return issues


def build_label_mismatch_issues(data):
    issues = []
    for _, row in data.iterrows():
        if not bool(row["cin_label_agreement"]):
            issues.append({
                "source_sheet": SOURCE_SHEET,
                "source_row_number": int(row["source_row_number"]),
                "source_id": str(row["patient_id"]),
                "column_name": "cin_general",
                "issue_code": "cin_label_mismatch",
                "issue_message": "Derived CIN does not match provided CIN label",
                "severity": "warning",
                "raw_value": {
                    "provided": bool(row["cin_general"]),
                    "derived": bool(row["derived_cin"]),
                },
            })
        if not bool(row["kdigo_label_agreement"]):
            derived_kdigo = bool(
                (row["creatinine_delta"] >= KDIGO_DELTA_THRESHOLD)
                or (row["creatinine_ratio"] >= KDIGO_RATIO_THRESHOLD)
            )
            issues.append({
                "source_sheet": SOURCE_SHEET,
                "source_row_number": int(row["source_row_number"]),
                "source_id": str(row["patient_id"]),
                "column_name": "kdigo_aki",
                "issue_code": "kdigo_label_mismatch",
                "issue_message": "Derived CIN does not match provided KDIGO label",
                "severity": "warning",
                "raw_value": {
                    "provided": bool(row["kdigo_aki"]),
                    "derived": derived_kdigo,
                },
            })
    return issues

def build_weight_issues(data):
    issues = []
    suspicious = data[data["weight"] < MIN_PLAUSIBLE_WEIGHT_KG]
    for _, row in suspicious.iterrows():
        issues.append({
            "source_sheet": SOURCE_SHEET,
            "source_row_number": int(row["source_row_number"]),
            "source_id": str(row["patient_id"]),
            "column_name": "weight",
            "issue_code": "implausible_weight",
            "issue_message": (
                f"Adult weight below {MIN_PLAUSIBLE_WEIGHT_KG} kg "
                "is physically implausible"
            ),
            "severity": "warning",
            "raw_value": float(row["weight"]),
        })
    return issues

def transform_with_issues(input_file=INPUT_FILE):
    raw = load_extracted(input_file)
    raw = add_source_metadata(raw)

    incomplete_mask = raw[KEY_COLUMNS].isna().any(axis=1)
    rejected = raw[incomplete_mask]
    issues = build_missing_issues(rejected)

    data = raw[~incomplete_mask].reset_index(drop=True)
    data = normalize_binary_columns(data)
    data = normalize_clinical_labels(data)
    data = map_sex(data)
    data = cast_types(data)
    data = derive_features(data)

    issues.extend(build_label_mismatch_issues(data))
    issues.extend(build_weight_issues(data))
    issues_df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    return data, issues_df


def transform_data(input_file=INPUT_FILE):
    data, _ = transform_with_issues(input_file)
    return data


def save_data(data, output_file=OUTPUT_FILE):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_file, index=False)
    return output_file


def main():
    raw = load_extracted()
    data, issues = transform_with_issues()
    output_file = save_data(data)

    rows_dropped = len(raw) - len(data)
    rejected_rows = issues.loc[
        issues["severity"] == "error", "source_row_number"
    ].nunique()
    warnings = int((issues["severity"] == "warning").sum())
    cin_agreement = data["cin_label_agreement"].mean() * 100
    kdigo_agreement = data["kdigo_label_agreement"].mean() * 100

    print(f"Transformed {len(raw)} rows -> {len(data)} rows")
    print(f"Rows dropped (incomplete): {rows_dropped}")
    print(f"Quality issues: {len(issues)} "
          f"(rejected rows: {rejected_rows}, warnings: {warnings})")
    print(f"Columns: {len(data.columns)}")
    print(f"CIN label agreement: {cin_agreement:.1f}%")
    print(f"KDIGO label agreement: {kdigo_agreement:.1f}%")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
