from pathlib import Path

import pandas as pd

from src.extract import COLUMN_NAMES, SOURCE_SHEET

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_FILE = PROJECT_ROOT / "data" / "raw" / "CIN_organized final.xlsx"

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

REQUIRED_COLUMNS = list(COLUMN_NAMES.values())

OPTIONAL_COLUMNS = ["pc_aki_manual"]

RAW_BINARY_COLUMNS = [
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
]

REQUIRED_VALUE_COLUMNS = [
    "patient_id",
    "age",
    "sex",
    "weight",
    "egfr",
    "baseline_scr_mg_dl",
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
    "ct_type",
    "ct_indication_group",
    "prior_kidney_transplant",
]

MIN_PLAUSIBLE_WEIGHT_KG = 30

NUMERIC_RANGES = {
    "age": (18, 110),
    "weight": (1, 200),
    "egfr": (0, 200),
    "contrast_volume_ml": (0, 250),
    "baseline_scr_mg_dl": (0.1, 15),
    "earliest_post_ct_creatinine": (0.1, 15),
    "peak_creatinine_24_96h": (0.1, 15),
    "discharge_scr_mg_dl": (0.1, 15),
}

ALLOWED_DOMAINS = {
    "sex": {"1", "2"},
    "ct_type": {
        "abdominal/pelvic ct",
        "thoracic ct",
        "cranial ct",
        "other",
        "ct angiography",
    },
    "ct_indication_group": {
        "infection / sepsis",
        "other / non-specific",
        "inflammatory / surgical abdomen",
        "vascular / neurovascular",
        "malignancy / mass",
        "trauma",
    },
    "cin_general_criteria": {"cin", "no cin"},
    "kdigo_criteria": {"aki", "no aki"},
}

YES_NO_DOMAIN = {"yes", "no", "true", "false"}
PRE_CT_YES_NO_DOMAIN = YES_NO_DOMAIN | {"1", "0"}
PRE_CT_OPTIONAL_VALUE_COLUMNS = {"weight"}

PRE_CT_REQUIRED_COLUMNS = [
    "patient_id",
    "age",
    "sex",
    "weight",
    "egfr",
    "baseline_scr_mg_dl",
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
    "ct_type",
    "ct_indication_group",
    "prior_kidney_transplant",
]

PRE_CT_BINARY_COLUMNS = [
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

PRE_CT_NUMERIC_RANGES = {
    "age": (18, 110),
    "weight": (30, 200),
    "egfr": (0, 200),
    "baseline_scr_mg_dl": (0.1, 15),
}

PRE_CT_ALLOWED_DOMAINS = {
    "sex": {"1", "2", "male", "female"},
    "ct_type": ALLOWED_DOMAINS["ct_type"],
    "ct_indication_group": ALLOWED_DOMAINS["ct_indication_group"],
}

FORBIDDEN_FEATURE_COLUMNS = {
    "patient_id",
    "source_row_number",
    "source_sheet",
    "patient_row_id",
    "batch_id",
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
    "cin_general_criteria",
    "kdigo_criteria",
    "persistent_renal_dysfunction_day30",
    "death_within_30_days",
    "new_rrt_dialysis_within_30_days",
    "make30",
    "contrast_volume_ml",
    "cin_risk_tier",
    "severity_label",
}


class ValidationError(ValueError):
    pass


def _issue(row_number, source_id, column_name, issue_code, message, severity, raw_value):
    return {
        "source_sheet": SOURCE_SHEET,
        "source_row_number": int(row_number),
        "source_id": str(source_id),
        "column_name": column_name,
        "issue_code": issue_code,
        "issue_message": message,
        "severity": severity,
        "raw_value": raw_value,
    }


def _row_number(data, offset):
    if "source_row_number" in data.columns:
        value = data.iloc[offset]["source_row_number"]
        if pd.notna(value):
            return int(value)
    return offset + 2


def _normalize_text(value):
    return str(value).strip().lower()


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def validate_schema(data):
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValidationError(
            "Missing required columns: " + ", ".join(missing)
        )
    if len(data) == 0:
        raise ValidationError("Dataset contains no rows")
    return True


def assert_leakage_safe_features(feature_columns):
    forbidden = sorted(set(feature_columns) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise ValidationError(
            "Forbidden leakage columns in ML features: " + ", ".join(forbidden)
        )
    return True


def validate_data(data, source_sheet=SOURCE_SHEET):
    validate_schema(data)
    frame = data.copy()
    if "source_row_number" not in frame.columns:
        frame.insert(0, "source_row_number", range(2, len(frame) + 2))

    issues = []
    seen_ids = {}
    for offset, (_, row) in enumerate(frame.iterrows()):
        row_number = _row_number(frame, offset)
        source_id = row.get("patient_id")

        for column in REQUIRED_VALUE_COLUMNS:
            if _is_missing(row.get(column)):
                issues.append(_issue(
                    row_number, source_id, column, "missing_value",
                    f"Missing required value in {column}", "error", None,
                ))

        patient_id = row.get("patient_id")
        if not _is_missing(patient_id):
            key = str(patient_id)
            if key in seen_ids:
                issues.append(_issue(
                    row_number, patient_id, "patient_id", "duplicate_patient_id",
                    f"Duplicate patient_id {key} (first seen row {seen_ids[key]})",
                    "error", patient_id,
                ))
            else:
                seen_ids[key] = row_number

        for column, (low, high) in NUMERIC_RANGES.items():
            value = row.get(column)
            if _is_missing(value):
                continue
            number = pd.to_numeric(value, errors="coerce")
            if pd.isna(number):
                issues.append(_issue(
                    row_number, source_id, column, "invalid_numeric",
                    f"{column} is not numeric", "error", value,
                ))
            elif column == "weight" and 0 < number < MIN_PLAUSIBLE_WEIGHT_KG:
                issues.append(_issue(
                    row_number, source_id, column, "implausible_weight",
                    (
                        f"Adult weight below {MIN_PLAUSIBLE_WEIGHT_KG} kg "
                        "is physically implausible"
                    ),
                    "warning", value,
                ))
            elif number < low or number > high:
                issues.append(_issue(
                    row_number, source_id, column, "out_of_range",
                    f"{column}={number} outside allowed range [{low}, {high}]",
                    "error", value,
                ))

        ct_date = row.get("ct_date")
        if not _is_missing(ct_date) and pd.isna(pd.to_datetime(ct_date, errors="coerce")):
            issues.append(_issue(
                row_number, source_id, "ct_date", "invalid_date",
                "ct_date could not be parsed as a date", "error", ct_date,
            ))

        for column, allowed in ALLOWED_DOMAINS.items():
            value = row.get(column)
            if _is_missing(value):
                continue
            normalized = _normalize_text(value)
            if column == "sex" and isinstance(value, (int, float)):
                normalized = str(int(value))
            if normalized not in allowed:
                issues.append(_issue(
                    row_number, source_id, column, "invalid_domain",
                    f"{column}={value!r} is not in allowed values",
                    "error", value,
                ))

        for column in RAW_BINARY_COLUMNS:
            value = row.get(column)
            if _is_missing(value):
                continue
            if _normalize_text(value) not in YES_NO_DOMAIN:
                issues.append(_issue(
                    row_number, source_id, column, "invalid_domain",
                    f"{column}={value!r} is not Yes/No",
                    "error", value,
                ))

    return pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def validate_pre_ct_schema(data):
    missing = [
        column for column in PRE_CT_REQUIRED_COLUMNS
        if column not in data.columns
    ]
    if missing:
        raise ValidationError(
            "Missing pre-CT columns: " + ", ".join(missing)
        )
    if len(data) == 0:
        raise ValidationError("Dataset contains no rows")
    return True


def _normalize_pre_ct_value(column, value):
    if column == "sex":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if float(value).is_integer():
                return str(int(value))
        return _normalize_text(value)
    return _normalize_text(value)


def _normalize_pre_ct_binary(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value).is_integer():
            return str(int(value))
    return _normalize_text(value)


def validate_pre_ct_data(data, source_sheet=SOURCE_SHEET):
    validate_pre_ct_schema(data)
    frame = data.copy()
    if "source_row_number" not in frame.columns:
        frame.insert(0, "source_row_number", range(2, len(frame) + 2))

    issues = []
    for offset, (_, row) in enumerate(frame.iterrows()):
        row_number = _row_number(frame, offset)
        source_id = row.get("patient_id")

        for column in PRE_CT_REQUIRED_COLUMNS:
            if column in PRE_CT_OPTIONAL_VALUE_COLUMNS:
                continue
            if _is_missing(row.get(column)):
                issues.append(_issue(
                    row_number, source_id, column, "missing_value",
                    f"Missing required pre-CT value in {column}",
                    "error", None,
                ))

        for column, (low, high) in PRE_CT_NUMERIC_RANGES.items():
            value = row.get(column)
            if _is_missing(value):
                continue
            number = pd.to_numeric(value, errors="coerce")
            if pd.isna(number):
                issues.append(_issue(
                    row_number, source_id, column, "invalid_numeric",
                    f"{column} is not numeric", "error", value,
                ))
            elif column == "weight" and 0 < number < MIN_PLAUSIBLE_WEIGHT_KG:
                issues.append(_issue(
                    row_number, source_id, column, "implausible_weight",
                    (
                        f"Adult weight below {MIN_PLAUSIBLE_WEIGHT_KG} kg "
                        "will be treated as missing"
                    ),
                    "warning", value,
                ))
            elif number < low or number > high:
                issues.append(_issue(
                    row_number, source_id, column, "out_of_range",
                    f"{column}={number} outside allowed range [{low}, {high}]",
                    "error", value,
                ))

        for column, allowed in PRE_CT_ALLOWED_DOMAINS.items():
            value = row.get(column)
            if _is_missing(value):
                continue
            normalized = _normalize_pre_ct_value(column, value)
            if normalized not in allowed:
                issues.append(_issue(
                    row_number, source_id, column, "invalid_domain",
                    f"{column}={value!r} is not in allowed values",
                    "error", value,
                ))

        for column in PRE_CT_BINARY_COLUMNS:
            value = row.get(column)
            if _is_missing(value):
                continue
            if isinstance(value, bool):
                continue
            if _normalize_pre_ct_binary(value) not in PRE_CT_YES_NO_DOMAIN:
                issues.append(_issue(
                    row_number, source_id, column, "invalid_domain",
                    f"{column}={value!r} is not Yes/No",
                    "error", value,
                ))

    return pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def invalid_row_numbers(issues):
    if issues.empty:
        return set()
    errors = issues.loc[issues["severity"] == "error"]
    return set(errors["source_row_number"].astype(int).tolist())


def count_error_rows(issues):
    return len(invalid_row_numbers(issues))
