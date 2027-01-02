import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_SECRET_KEY", "test-key")
os.environ.setdefault("SUPABASE_BUCKET", "test-bucket")

import pandas as pd

from src.extract import extract_data
from src.validate import (
    FORBIDDEN_FEATURE_COLUMNS,
    PRE_CT_REQUIRED_COLUMNS,
    ValidationError,
    assert_leakage_safe_features,
    count_error_rows,
    validate_data,
    validate_pre_ct_data,
    validate_pre_ct_schema,
    validate_schema,
)

RAW_BASE_ROW = {
    "patient_id": 1,
    "age": 50,
    "ct_date": pd.Timestamp("2026-01-01"),
    "sex": 1,
    "weight": 80.0,
    "egfr": 90.0,
    "diabetes": "No",
    "hypertension": "No",
    "heart_failure": "No",
    "ckd": "No",
    "coronary_artery_disease": "No",
    "peripheral_vascular_disease": "No",
    "liver_failure": "No",
    "anemia": "No",
    "cerebrovascular_disease": "No",
    "dyslipidemia": "No",
    "smoking_status": "No",
    "ct_type": "Abdominal/Pelvic CT",
    "ct_indication_group": "Other / Non-specific",
    "contrast_volume_ml": 120.0,
    "baseline_scr_mg_dl": 1.0,
    "earliest_post_ct_creatinine": 1.0,
    "peak_creatinine_24_96h": 1.0,
    "cin_general_criteria": "No CIN",
    "kdigo_criteria": "No AKI",
    "pc_aki_manual": "No",
    "prior_kidney_transplant": "No",
    "discharge_scr_mg_dl": 1.0,
    "persistent_renal_dysfunction_day30": "no",
    "death_within_30_days": "no",
    "new_rrt_dialysis_within_30_days": "no",
    "make30": "no",
}


def make_row(**overrides):
    row = dict(RAW_BASE_ROW)
    row.update(overrides)
    return row


def validate_rows(rows):
    return validate_data(pd.DataFrame(rows))


class ValidationTests(unittest.TestCase):

    def test_valid_row_has_no_issues(self):
        issues = validate_rows([make_row()])
        self.assertTrue(issues.empty)

    def test_schema_rejects_missing_columns_and_empty_data(self):
        frame = pd.DataFrame([RAW_BASE_ROW]).drop(columns=["age"])
        with self.assertRaises(ValidationError):
            validate_schema(frame)
        with self.assertRaises(ValidationError):
            validate_schema(pd.DataFrame(columns=list(RAW_BASE_ROW)))

    def test_missing_post_ct_fields_are_kept_and_low_weight_is_warning(self):
        rows = [
            make_row(patient_id=1, earliest_post_ct_creatinine=None),
            make_row(patient_id=2, pc_aki_manual=None),
            make_row(patient_id=3, weight=20.0),
        ]
        issues = validate_rows(rows)

        self.assertEqual(count_error_rows(issues), 0)
        warnings = issues[issues["severity"] == "warning"]
        self.assertEqual(warnings["issue_code"].tolist(), ["implausible_weight"])
        self.assertEqual(int(warnings.iloc[0]["source_row_number"]), 4)

    def test_range_anomalies_flagged_correctly(self):
        rows = [
            make_row(patient_id=3, weight=3.0),
            make_row(patient_id=4, weight=20.0),
            make_row(patient_id=5, age=120),
            make_row(patient_id=6, egfr=250.0),
            make_row(patient_id=7, weight=250.0),
        ]
        issues = validate_rows(rows)

        errors = issues[issues["severity"] == "error"]
        warnings = issues[issues["severity"] == "warning"]
        self.assertEqual(errors["issue_code"].tolist(), ["out_of_range"] * 3)
        self.assertEqual(errors["column_name"].tolist(), ["age", "egfr", "weight"])
        self.assertEqual(warnings["issue_code"].tolist(), ["implausible_weight"] * 2)
        self.assertEqual(count_error_rows(issues), 3)

    def test_invalid_domains_and_date_flag_errors(self):
        rows = [
            make_row(patient_id=7, sex=3),
            make_row(patient_id=8, diabetes="maybe"),
            make_row(patient_id=9, ct_type="Unknown CT"),
            make_row(patient_id=10, cin_general_criteria="maybe"),
            make_row(patient_id=11, ct_date="not-a-date"),
        ]
        issues = validate_rows(rows)

        errors = issues[issues["severity"] == "error"]
        codes = set(errors["issue_code"])
        self.assertIn("invalid_domain", codes)
        self.assertIn("invalid_date", codes)
        self.assertEqual(count_error_rows(issues), 5)

    def test_non_numeric_numeric_column_is_error(self):
        issues = validate_rows([make_row(patient_id=12, age="abc")])
        errors = issues[issues["severity"] == "error"]
        self.assertEqual(errors["issue_code"].tolist(), ["invalid_numeric"])
        self.assertEqual(errors["column_name"].tolist(), ["age"])

    def test_duplicate_patient_id_rejects_later_row(self):
        rows = [make_row(patient_id=99), make_row(patient_id=99)]
        issues = validate_rows(rows)
        errors = issues[issues["severity"] == "error"]
        self.assertEqual(errors["issue_code"].tolist(), ["duplicate_patient_id"])
        self.assertEqual(int(errors.iloc[0]["source_row_number"]), 3)

    def test_leakage_guard_rejects_forbidden_columns(self):
        safe = ["age", "sex", "weight", "egfr", "baseline_scr_mg_dl", "ct_type"]
        self.assertTrue(assert_leakage_safe_features(safe))
        with self.assertRaises(ValidationError):
            assert_leakage_safe_features(["age", "peak_creatinine_24_96h"])
        with self.assertRaises(ValidationError):
            assert_leakage_safe_features(["age", "derived_cin"])
        self.assertIn("contrast_volume_ml", FORBIDDEN_FEATURE_COLUMNS)

    def test_mismatched_schema_does_not_mutate_input(self):
        frame = pd.DataFrame([make_row()])
        validate_data(frame)
        self.assertNotIn("source_row_number", frame.columns)

    def test_real_extracted_dataset_validation_counts(self):
        raw = extract_data()
        issues = validate_data(raw)

        self.assertEqual(len(raw), 1359)
        errors = issues[issues["severity"] == "error"]
        warnings = issues[issues["severity"] == "warning"]
        self.assertEqual(len(errors), 0)
        self.assertEqual(
            warnings["issue_code"].value_counts().to_dict(),
            {"implausible_weight": 12},
        )
        self.assertEqual(count_error_rows(issues), 0)


def make_pre_ct_row(**overrides):
    row = {
        column: RAW_BASE_ROW[column]
        for column in PRE_CT_REQUIRED_COLUMNS
    }
    row.update(overrides)
    return row


class PreCtValidationTests(unittest.TestCase):

    def test_valid_pre_ct_rows_have_no_issues(self):
        rows = [
            make_pre_ct_row(),
            make_pre_ct_row(patient_id=2, sex="female", diabetes=True),
            make_pre_ct_row(
                patient_id=3, sex="male", ct_type="Cranial CT",
                ct_indication_group="Trauma",
            ),
        ]
        self.assertTrue(validate_pre_ct_data(pd.DataFrame(rows)).empty)

    def test_pre_ct_schema_rejects_missing_columns_and_empty_data(self):
        frame = pd.DataFrame([make_pre_ct_row()]).drop(columns=["egfr"])
        with self.assertRaises(ValidationError):
            validate_pre_ct_schema(frame)
        with self.assertRaises(ValidationError):
            validate_pre_ct_data(pd.DataFrame([make_pre_ct_row()]).iloc[0:0])

    def test_pre_ct_validation_reports_ranges_domains_and_missing(self):
        rows = [
            make_pre_ct_row(patient_id="bad-row", age=150, sex="x", diabetes="maybe"),
            make_pre_ct_row(patient_id="missing-row", weight="abc", egfr=None),
        ]
        issues = validate_pre_ct_data(pd.DataFrame(rows))
        errors = issues[issues["severity"] == "error"]
        self.assertEqual(errors["issue_code"].tolist().count("out_of_range"), 1)
        self.assertEqual(errors["issue_code"].tolist().count("invalid_numeric"), 1)
        self.assertEqual(errors["issue_code"].tolist().count("missing_value"), 1)
        self.assertEqual(errors["issue_code"].tolist().count("invalid_domain"), 2)
        self.assertEqual(
            set(errors["column_name"]),
            {"age", "sex", "diabetes", "weight", "egfr"},
        )

    def test_pre_ct_accepts_numeric_yes_no_and_blank_weight(self):
        rows = [
            make_pre_ct_row(
                patient_id="numeric-binaries",
                sex="male",
                diabetes=1,
                hypertension=0.0,
                ckd="1",
                smoking_status="0",
            ),
            make_pre_ct_row(patient_id="blank-weight", weight=None),
        ]
        issues = validate_pre_ct_data(pd.DataFrame(rows))
        self.assertTrue(issues.empty)

    def test_pre_ct_validation_does_not_mutate_input(self):
        frame = pd.DataFrame([make_pre_ct_row()])
        validate_pre_ct_data(frame)
        self.assertNotIn("source_row_number", frame.columns)

    def test_pre_ct_low_weight_is_warning_not_error(self):
        issues = validate_pre_ct_data(
            pd.DataFrame([make_pre_ct_row(weight=20.0)])
        )
        self.assertEqual(count_error_rows(issues), 0)
        self.assertEqual(issues["issue_code"].tolist(), ["implausible_weight"])
        self.assertEqual(issues["severity"].tolist(), ["warning"])


if __name__ == "__main__":
    unittest.main()
