import json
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

from src.build_dataset import SEVERITY_CLASSES, build_ml_dataset
from src.model import (
    DEFAULT_FLAG_THRESHOLD,
    assign_risk_tiers,
    binary_metrics,
    bootstrap_confidence_interval,
    expected_calibration_error,
    multiclass_metrics,
    run_modeling,
    threshold_analysis,
    tier_analysis,
)
from sklearn.metrics import roc_auc_score


class MetricHelperTests(unittest.TestCase):

    def test_expected_calibration_error_perfect_and_bad(self):
        self.assertAlmostEqual(
            expected_calibration_error([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]),
            0.0,
        )
        self.assertGreater(
            expected_calibration_error([0, 0, 0, 0], [0.9, 0.9, 0.9, 0.9]),
            0.5,
        )

    def test_binary_metrics_perfect_separation(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([0.01, 0.02, 0.03, 0.8, 0.9, 0.95])
        metrics = binary_metrics(y, p, high_threshold=0.15, medium_low_threshold=0.05)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertAlmostEqual(metrics["brier"], metrics["brier"])
        self.assertLess(metrics["brier"], 0.05)
        self.assertEqual(metrics["sensitivity_at_high"], 1.0)
        self.assertEqual(metrics["specificity_at_high"], 1.0)
        self.assertEqual(metrics["precision_at_high"], 1.0)

    def test_risk_tiers_boundaries(self):
        tiers = assign_risk_tiers([0.0, 0.049, 0.05, 0.149, 0.15, 0.9], 0.05, 0.15)
        self.assertEqual(
            tiers.tolist(),
            ["low", "low", "medium", "medium", "high", "high"],
        )

    def test_tier_analysis_counts_and_observed_rates(self):
        y = np.array([0, 0, 0, 1, 1])
        p = np.array([0.01, 0.02, 0.08, 0.18, 0.9])
        rows = tier_analysis(y, p, 0.05, 0.15)
        by_tier = {row["tier"]: row for row in rows}
        self.assertEqual(by_tier["low"]["count"], 2)
        self.assertEqual(by_tier["low"]["observed_cin_rate"], 0.0)
        self.assertEqual(by_tier["medium"]["count"], 1)
        self.assertEqual(by_tier["medium"]["positives"], 0)
        self.assertEqual(by_tier["high"]["count"], 2)
        self.assertEqual(by_tier["high"]["observed_cin_rate"], 1.0)
        self.assertAlmostEqual(
            sum(row["share"] for row in rows), 1.0
        )

    def test_multiclass_metrics_perfect_and_imbalanced(self):
        classes = ["a", "b", "c"]
        y = np.array([0, 0, 1, 1, 2, 2])
        perfect = multiclass_metrics(y, y, classes)
        self.assertAlmostEqual(perfect["macro_f1"], 1.0)
        self.assertAlmostEqual(perfect["balanced_accuracy"], 1.0)
        self.assertEqual(perfect["a_recall"], 1.0)
        self.assertEqual(perfect["c_f1"], 1.0)

        majority = np.zeros_like(y)
        poor = multiclass_metrics(y, majority, classes)
        self.assertEqual(poor["b_recall"], 0.0)
        self.assertEqual(poor["c_recall"], 0.0)
        self.assertLess(poor["balanced_accuracy"], 0.5)

    def test_bootstrap_ci_is_deterministic_and_ordered(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        first = bootstrap_confidence_interval(
            y, p, roc_auc_score, n_boot=50, seed=42
        )
        second = bootstrap_confidence_interval(
            y, p, roc_auc_score, n_boot=50, seed=42
        )
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        self.assertGreaterEqual(first[0], 0.0)
        self.assertLessEqual(first[1], 1.0)

    def test_threshold_analysis_counts_and_monotonic_metrics(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([0.01, 0.02, 0.12, 0.16, 0.4, 0.9])
        rows = threshold_analysis(y, p, thresholds=[0.15, 0.5])
        by_threshold = {row["threshold"]: row for row in rows}

        self.assertEqual(by_threshold[0.15]["true_positives"], 3)
        self.assertEqual(by_threshold[0.15]["false_positives"], 0)
        self.assertEqual(by_threshold[0.15]["true_negatives"], 3)
        self.assertEqual(by_threshold[0.15]["false_negatives"], 0)
        self.assertEqual(by_threshold[0.15]["sensitivity"], 1.0)
        self.assertEqual(by_threshold[0.15]["specificity"], 1.0)
        self.assertEqual(by_threshold[0.15]["precision"], 1.0)

        self.assertEqual(by_threshold[0.5]["true_positives"], 1)
        self.assertEqual(by_threshold[0.5]["false_negatives"], 2)
        self.assertEqual(by_threshold[0.5]["flagged_count"], 1)
        self.assertEqual(by_threshold[0.5]["flag_rate"], 1 / 6)
        self.assertLess(
            by_threshold[0.5]["sensitivity"],
            by_threshold[0.15]["sensitivity"],
        )


class ModelingSmokeTests(unittest.TestCase):

    def test_run_modeling_smoke_writes_outputs(self):
        dataset = build_ml_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            payload = run_modeling(
                dataset=dataset,
                output_dir=tmp,
                n_splits=2,
                n_repeats=1,
                inner_splits=2,
                bootstrap=10,
                seed=42,
            )
            metrics_file = Path(payload["metrics_file"])
            self.assertTrue(metrics_file.exists())
            saved = json.loads(metrics_file.read_text(encoding="utf-8"))

            self.assertEqual(saved["rows"], 1359)
            self.assertEqual(saved["feature_set_version"], "2.0.0")
            self.assertIn("CA_AKI_Analysis.ipynb", saved["modeling_reference"])
            self.assertEqual(saved["feature_columns"], dataset["metadata"]["feature_columns"])
            self.assertIn("preprocessing", saved)
            self.assertIn("binary_models", saved)
            self.assertIn("multiclass_models", saved)
            self.assertIn("logistic_regression", saved["binary_models"])
            self.assertIn("decision_tree", saved["binary_models"])
            self.assertIn("random_forest", saved["binary_models"])
            self.assertEqual(
                set(saved["multiclass_best_model"]["classes"]),
                set(SEVERITY_CLASSES),
            )
            self.assertEqual(
                len(saved["multiclass_best_model"]["confusion_matrix_repeat0"]),
                len(SEVERITY_CLASSES),
            )
            self.assertIn(
                saved["binary_best_model"]["name"],
                saved["binary_models"],
            )
            self.assertIn(
                saved["multiclass_best_model"]["name"],
                saved["multiclass_models"],
            )
            self.assertIn(
                "hist_gradient_boosting_calibrated",
                saved["binary_models"],
            )
            self.assertEqual(saved["binary_best_model"]["status"], "primary")
            self.assertEqual(
                saved["multiclass_best_model"]["status"],
                "experimental_secondary",
            )
            self.assertIn("bootstrap_ci", saved["binary_best_model"])
            self.assertIn("tier_analysis_repeat0", saved["binary_best_model"])
            self.assertIn(
                "threshold_analysis_repeat0", saved["binary_best_model"]
            )
            self.assertEqual(
                len(saved["binary_best_model"]["threshold_analysis_repeat0"]),
                7,
            )
            self.assertIn("temporal_validation", saved)
            self.assertEqual(saved["temporal_validation"]["cutoff_year"], 2023)
            self.assertEqual(
                saved["temporal_validation"]["train_rows"], 871
            )
            self.assertEqual(saved["temporal_validation"]["test_rows"], 488)
            self.assertIn("feature_ablation", saved)
            self.assertIn(
                "permutation_importance", saved["binary_best_model"]
            )
            explainability = saved["explainability"]
            self.assertEqual(
                explainability["permutation_importance"]["scoring"], "roc_auc"
            )
            self.assertEqual(
                explainability["permutation_importance"]["features"][0]["feature"],
                "age",
            )
            self.assertTrue(
                explainability["logistic_regression_coefficients"]["features"]
            )
            self.assertTrue(
                explainability["random_forest_feature_importance"]["features"]
            )

            binary_artifact = joblib.load(
                Path(tmp) / saved["binary_best_model"]["artifact"]
            )
            self.assertEqual(binary_artifact["feature_set_version"], "2.0.0")
            self.assertEqual(
                binary_artifact["flag_threshold"], DEFAULT_FLAG_THRESHOLD
            )
            self.assertEqual(binary_artifact["status"], "primary")
            self.assertEqual(
                binary_artifact["risk_tier_thresholds"],
                {"low_upper": 0.05, "medium_upper": 0.15},
            )
            multiclass_artifact = joblib.load(
                Path(tmp) / saved["multiclass_best_model"]["artifact"]
            )
            self.assertEqual(multiclass_artifact["classes"], SEVERITY_CLASSES)
            self.assertEqual(
                multiclass_artifact["status"], "experimental_secondary"
            )


if __name__ == "__main__":
    unittest.main()
