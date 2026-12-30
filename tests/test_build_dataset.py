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

import pandas as pd

from src.build_dataset import (
    CT_INDICATION_GROUPS,
    CT_TYPES,
    EGFR_STAGES,
    OUTPUT_DIR,
    SEVERITY_CLASSES,
    build_ml_dataset,
    save_ml_dataset,
)
from src.build_dataset import INPUT_FILE
from src.validate import (
    FORBIDDEN_FEATURE_COLUMNS,
    ValidationError,
    assert_leakage_safe_features,
)


class BuildDatasetTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.clean = pd.read_csv(INPUT_FILE)
        cls.dataset = build_ml_dataset(cls.clean)

    def test_real_dataset_shapes_and_targets(self):
        dataset = self.dataset
        features = dataset["features"]

        self.assertEqual(len(features), 1346)
        self.assertEqual(features.shape[1], 39)
        self.assertEqual(int(dataset["target_cin"].sum()), 161)
        self.assertAlmostEqual(dataset["target_cin"].mean(), 161 / 1346, places=5)
        self.assertEqual(
            dataset["severity_label"].value_counts().to_dict(),
            {"no_cin": 1185, "cin_non_severe": 135, "cin_severe": 26},
        )
        self.assertEqual(len(dataset["patient_id"]), 1346)

    def test_features_are_leakage_safe_and_numeric(self):
        features = self.dataset["features"]

        assert_leakage_safe_features(features.columns)
        self.assertTrue(
            set(features.columns).isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
        )
        forbidden = [
            "patient_id",
            "source_row_number",
            "ct_date",
            "contrast_volume_ml",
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
            "make30",
        ]
        for column in forbidden:
            self.assertNotIn(column, features.columns)

        for column in features.columns:
            self.assertTrue(pd.api.types.is_numeric_dtype(features[column]), column)
        self.assertFalse(features.isna().any().any())
        self.assertFalse((features == float("inf")).any().any())

    def test_engineered_features_match_source_columns(self):
        features = self.dataset["features"]
        source = self.clean.reset_index(drop=True)

        expected_ratio = source["weight"] / source["egfr"]
        self.assertTrue(
            (features["weight_to_egfr_ratio"] - expected_ratio).abs().max() < 1e-9
        )
        self.assertTrue((features["egfr_below_60"] == (source["egfr"] < 60)).all())
        self.assertTrue((features["age_ge_65"] == (source["age"] >= 65)).all())
        self.assertTrue((features["sex_male"] == (source["sex"] == "male")).all())

        ct_feature_columns = [
            column for column in features.columns if column.startswith("ct_type_")
        ]
        self.assertEqual(len(ct_feature_columns), len(CT_TYPES))
        self.assertTrue((features[ct_feature_columns].sum(axis=1) == 1).all())

        indication_columns = [
            column for column in features.columns
            if column.startswith("ct_indication_")
        ]
        self.assertEqual(len(indication_columns), len(CT_INDICATION_GROUPS))
        self.assertTrue((features[indication_columns].sum(axis=1) == 1).all())

        egfr_columns = [
            column for column in features.columns if column.startswith("egfr_stage_")
        ]
        self.assertEqual(len(egfr_columns), len(EGFR_STAGES))
        self.assertTrue((features[egfr_columns].sum(axis=1) == 1).all())

    def test_severity_definition_for_edge_cases(self):
        base = self.clean.iloc[0].copy()
        rows = []
        cases = [
            (False, 1.0, 2.5, "no_cin"),
            (True, 1.0, 1.6, "cin_non_severe"),
            (True, 1.0, 2.1, "cin_severe"),
            (True, 1.0, 1.0, "cin_non_severe"),
        ]
        for index, (cin, baseline, peak, _) in enumerate(cases):
            row = base.copy()
            row["patient_id"] = f"edge-{index}"
            row["cin_general"] = cin
            row["baseline_scr_mg_dl"] = baseline
            row["peak_creatinine_24_96h"] = peak
            rows.append(row)

        dataset = build_ml_dataset(pd.DataFrame(rows))
        self.assertEqual(
            dataset["severity_label"].tolist(),
            [label for _, _, _, label in cases],
        )

    def test_manifest_contains_version_and_thresholds(self):
        metadata = self.dataset["metadata"]

        self.assertEqual(metadata["feature_set_version"], "1.0.0")
        self.assertEqual(metadata["rows"], 1346)
        self.assertEqual(metadata["feature_count"], 39)
        self.assertEqual(metadata["target"]["column"], "target_cin")
        self.assertEqual(metadata["target"]["source"], "cin_general")
        self.assertEqual(metadata["target"]["positives"], 161)
        self.assertEqual(metadata["severity"]["classes"], SEVERITY_CLASSES)
        self.assertEqual(
            metadata["severity"]["counts"],
            {"no_cin": 1185, "cin_non_severe": 135, "cin_severe": 26},
        )
        self.assertEqual(metadata["risk_tiers"]["thresholds"]["low_upper"], 0.05)
        self.assertIn(
            "contrast_volume_ml", metadata["excluded_from_features"]
        )

    def test_save_ml_dataset_writes_files_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = save_ml_dataset(self.dataset, tmp)
            second = save_ml_dataset(self.dataset, tmp)

            self.assertEqual(first["dataset_sha256"], second["dataset_sha256"])
            self.assertEqual(len(first["dataset_sha256"]), 64)
            for key in ["features_file", "targets_file", "manifest_file"]:
                self.assertTrue(Path(first[key]).exists())

            features = pd.read_csv(first["features_file"])
            targets = pd.read_csv(first["targets_file"])
            manifest = json.loads(Path(first["manifest_file"]).read_text(encoding="utf-8"))

            self.assertEqual(len(features), 1346)
            self.assertEqual(len(targets), 1346)
            self.assertEqual(
                list(targets.columns),
                ["patient_id", "target_cin", "severity_label"],
            )
            self.assertEqual(manifest["dataset_sha256"], first["dataset_sha256"])
            self.assertEqual(manifest["feature_columns"], list(features.columns))

    def test_missing_clean_columns_raise_validation_error(self):
        with self.assertRaises(ValidationError):
            build_ml_dataset(self.clean.drop(columns=["egfr"]))
        with self.assertRaises(ValidationError):
            build_ml_dataset(self.clean.drop(columns=["cin_general"]))

    def test_build_does_not_mutate_input(self):
        frame = self.clean.head(2).copy()
        before = frame.copy()
        build_ml_dataset(frame)
        pd.testing.assert_frame_equal(frame, before)


if __name__ == "__main__":
    unittest.main()
