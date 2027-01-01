import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_SECRET_KEY", "test-key")
os.environ.setdefault("SUPABASE_BUCKET", "test-bucket")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.build_dataset import (
    BINARY_FEATURES,
    INPUT_FILE,
    PRE_CT_INPUT_COLUMNS,
    RISK_TIER_THRESHOLDS,
    SEVERITY_CLASSES,
    build_ml_dataset,
    engineer_features,
    normalize_pre_ct_input,
)
from src.model import (
    DEFAULT_FLAG_THRESHOLD,
    assign_risk_tiers,
    make_model_pipeline,
)
from src.predict import (
    PREDICTION_COLUMNS,
    main,
    predict_pre_ct_data,
)
from src.validate import ValidationError


def _raw_pre_ct_input(clean_rows):
    raw = clean_rows[PRE_CT_INPUT_COLUMNS].copy()
    raw["sex"] = raw["sex"].map({"male": 1, "female": 2})
    for column in BINARY_FEATURES:
        raw[column] = raw[column].map({True: "Yes", False: "No"})
    return raw.reset_index(drop=True)


class PredictTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.clean = pd.read_csv(INPUT_FILE)
        dataset = build_ml_dataset(cls.clean)
        X = dataset["features"]
        y_binary = dataset["target_cin"].to_numpy()
        y_severity = dataset["severity_label"].map({
            name: index for index, name in enumerate(SEVERITY_CLASSES)
        }).to_numpy()

        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary_path = Path(cls.tmp.name) / "binary.joblib"
        cls.severity_path = Path(cls.tmp.name) / "severity.joblib"

        binary_model = make_model_pipeline(
            HistGradientBoostingClassifier(
                max_iter=20, max_depth=2, random_state=42
            )
        ).fit(X, y_binary)
        joblib.dump({
            "model_name": "test_binary_hgb",
            "model": binary_model,
            "feature_columns": list(X.columns),
            "feature_set_version": "2.0.0",
            "risk_tier_thresholds": dict(RISK_TIER_THRESHOLDS),
            "flag_threshold": DEFAULT_FLAG_THRESHOLD,
            "status": "primary",
        }, cls.binary_path)

        severity_model = make_model_pipeline(
            HistGradientBoostingClassifier(
                max_iter=20, max_depth=2, random_state=42
            )
        ).fit(X, y_severity)
        joblib.dump({
            "model_name": "test_severity_hgb",
            "model": severity_model,
            "feature_columns": list(X.columns),
            "feature_set_version": "2.0.0",
            "classes": list(SEVERITY_CLASSES),
            "status": "experimental_secondary",
        }, cls.severity_path)

        cls.binary_artifact = joblib.load(cls.binary_path)
        cls.severity_artifact = joblib.load(cls.severity_path)
        cls.raw_input = _raw_pre_ct_input(cls.clean.head(8))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_scores_valid_rows_and_matches_direct_model(self):
        result = predict_pre_ct_data(
            self.raw_input, binary_artifact=self.binary_artifact
        )
        predictions = result["predictions"]

        self.assertEqual(result["rows_scored"], 8)
        self.assertEqual(result["rows_rejected"], 0)
        self.assertTrue(result["issues"].empty)
        self.assertEqual(list(predictions.columns), PREDICTION_COLUMNS)
        self.assertEqual(
            predictions["patient_id"].tolist(),
            self.raw_input["patient_id"].astype(str).tolist(),
        )

        features = engineer_features(normalize_pre_ct_input(self.raw_input))
        columns = self.binary_artifact["feature_columns"]
        expected = self.binary_artifact["model"].predict_proba(
            features[columns]
        )[:, 1]
        np.testing.assert_allclose(
            predictions["cin_probability"].to_numpy(), expected
        )
        np.testing.assert_array_equal(
            predictions["risk_tier"].to_numpy(),
            assign_risk_tiers(expected, 0.05, 0.15).to_numpy(),
        )
        np.testing.assert_array_equal(
            predictions["high_risk_flag"].to_numpy(),
            expected >= DEFAULT_FLAG_THRESHOLD,
        )
        self.assertTrue(
            (predictions["flag_threshold"] == DEFAULT_FLAG_THRESHOLD).all()
        )
        self.assertTrue(
            (predictions["model_name"] == "test_binary_hgb").all()
        )
        self.assertTrue(
            (predictions["feature_set_version"] == "2.0.0").all()
        )

    def test_optional_experimental_severity_output(self):
        without = predict_pre_ct_data(
            self.raw_input, binary_artifact=self.binary_artifact
        )
        self.assertNotIn("experimental_severity", without["predictions"].columns)

        with_severity = predict_pre_ct_data(
            self.raw_input,
            binary_artifact=self.binary_artifact,
            severity_artifact=self.severity_artifact,
            include_severity=True,
        )
        predictions = with_severity["predictions"]
        self.assertIn("experimental_severity", predictions.columns)
        self.assertEqual(len(predictions), 8)
        self.assertTrue(
            predictions["experimental_severity"].isin(SEVERITY_CLASSES).all()
        )
        for column in PREDICTION_COLUMNS:
            self.assertIn(column, predictions.columns)

    def test_invalid_rows_rejected_unless_strict(self):
        invalid = self.raw_input.copy()
        invalid.loc[0, "age"] = 999
        invalid.loc[1, "diabetes"] = "maybe"

        result = predict_pre_ct_data(
            invalid, binary_artifact=self.binary_artifact
        )
        self.assertEqual(result["rows_scored"], 6)
        self.assertEqual(result["rows_rejected"], 2)
        errors = result["issues"]
        errors = errors[errors["severity"] == "error"]
        self.assertEqual(
            set(errors["column_name"]), {"age", "diabetes"}
        )
        self.assertNotIn(
            str(invalid.loc[0, "patient_id"]),
            result["predictions"]["patient_id"].tolist(),
        )
        self.assertNotIn(
            str(invalid.loc[1, "patient_id"]),
            result["predictions"]["patient_id"].tolist(),
        )

        with self.assertRaises(ValidationError):
            predict_pre_ct_data(
                invalid,
                binary_artifact=self.binary_artifact,
                strict=True,
            )

    def test_missing_required_column_raises_validation_error(self):
        broken = self.raw_input.drop(columns=["egfr"])
        with self.assertRaises(ValidationError):
            predict_pre_ct_data(broken, binary_artifact=self.binary_artifact)

    def test_low_weight_is_scored_with_pipeline_imputation(self):
        low_weight = self.raw_input.copy()
        low_weight.loc[0, "weight"] = 20.0
        result = predict_pre_ct_data(
            low_weight, binary_artifact=self.binary_artifact
        )
        self.assertEqual(result["rows_scored"], 8)
        self.assertEqual(result["rows_rejected"], 0)
        self.assertEqual(
            result["issues"]["issue_code"].tolist(), ["implausible_weight"]
        )

        features = engineer_features(normalize_pre_ct_input(low_weight))
        self.assertTrue(np.isnan(features.loc[0, "weight"]))
        expected = self.binary_artifact["model"].predict_proba(features)[:, 1]
        np.testing.assert_allclose(
            result["predictions"]["cin_probability"].to_numpy(), expected
        )

    def test_flag_threshold_override(self):
        result = predict_pre_ct_data(
            self.raw_input,
            binary_artifact=self.binary_artifact,
            flag_threshold=0.9,
        )
        predictions = result["predictions"]
        self.assertTrue((predictions["flag_threshold"] == 0.9).all())
        np.testing.assert_array_equal(
            predictions["high_risk_flag"].to_numpy(),
            predictions["cin_probability"].to_numpy() >= 0.9,
        )

    def test_missing_artifact_raises_file_not_found(self):
        missing = Path(self.tmp.name) / "missing.joblib"
        with self.assertRaises(FileNotFoundError):
            predict_pre_ct_data(
                self.raw_input, binary_artifact_path=missing
            )

    def test_cli_file_prediction_and_issue_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            input_csv = tmp / "new_patients.csv"
            output_csv = tmp / "predictions.csv"
            issues_csv = tmp / "issues.csv"

            invalid = self.raw_input.copy()
            invalid.loc[0, "age"] = 999
            invalid.to_csv(input_csv, index=False)

            exit_code = main([
                "--input", str(input_csv),
                "--output", str(output_csv),
                "--binary-artifact", str(self.binary_path),
                "--severity-artifact", str(self.severity_path),
                "--include-severity",
                "--issues-output", str(issues_csv),
            ])
            self.assertEqual(exit_code, 0)
            self.assertTrue(output_csv.exists())
            self.assertTrue(issues_csv.exists())
            predictions = pd.read_csv(output_csv)
            self.assertEqual(len(predictions), 7)
            self.assertIn("experimental_severity", predictions.columns)
            issues = pd.read_csv(issues_csv)
            self.assertIn("age", issues["column_name"].tolist())

            strict_code = main([
                "--input", str(input_csv),
                "--output", str(tmp / "strict.csv"),
                "--binary-artifact", str(self.binary_path),
                "--strict",
            ])
            self.assertEqual(strict_code, 1)
            self.assertFalse((tmp / "strict.csv").exists())


if __name__ == "__main__":
    unittest.main()
