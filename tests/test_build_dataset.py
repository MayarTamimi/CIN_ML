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

import numpy as np
import pandas as pd

from src.build_dataset import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    INPUT_FILE,
    MIN_PLAUSIBLE_WEIGHT_KG,
    NUMERIC_FEATURES,
    PRE_CT_INPUT_COLUMNS,
    SEVERITY_CLASSES,
    build_ml_dataset,
    engineer_features,
    normalize_pre_ct_input,
    save_ml_dataset,
)
from src.model import make_preprocessor
from src.validate import (
    FORBIDDEN_FEATURE_COLUMNS,
    ValidationError,
    assert_leakage_safe_features,
    validate_pre_ct_data,
)


class BuildDatasetTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.clean = pd.read_csv(INPUT_FILE)
        cls.dataset = build_ml_dataset(cls.clean)

    def test_real_dataset_shapes_and_targets(self):
        dataset = self.dataset
        features = dataset["features"]

        self.assertEqual(len(features), 1359)
        self.assertEqual(features.shape[1], 19)
        self.assertEqual(int(dataset["target_cin"].sum()), 161)
        self.assertAlmostEqual(dataset["target_cin"].mean(), 161 / 1359, places=5)
        self.assertEqual(
            dataset["severity_label"].value_counts().to_dict(),
            {"no_cin": 1198, "cin_non_severe": 135, "cin_severe": 26},
        )
        self.assertEqual(len(dataset["patient_id"]), 1359)
        self.assertEqual(len(dataset["ct_date"]), 1359)
        self.assertTrue(
            set(dataset["ct_date"]).issubset(set(pd.to_datetime(self.clean["ct_date"])))
        )

    def test_features_follow_pre_ct_whitelist_and_are_leakage_safe(self):
        features = self.dataset["features"]

        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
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

        for column in NUMERIC_FEATURES:
            self.assertTrue(pd.api.types.is_numeric_dtype(features[column]), column)
        for column in BINARY_FEATURES:
            self.assertTrue(set(features[column].unique()).issubset({0, 1}))
        for column in CATEGORICAL_FEATURES:
            self.assertTrue(features[column].map(type).eq(str).all())

        self.assertEqual(
            features.isna().sum().to_dict(),
            {column: (12 if column == "weight" else 0) for column in FEATURE_COLUMNS},
        )
        self.assertFalse(np.isinf(features.select_dtypes(include=[np.number])).any().any())

    def test_feature_values_match_clean_source(self):
        features = self.dataset["features"]
        source = self.clean.reset_index(drop=True)

        expected_weight = source["weight"].astype(float).where(
            source["weight"] >= MIN_PLAUSIBLE_WEIGHT_KG
        )
        np.testing.assert_allclose(
            features["weight"].to_numpy(),
            expected_weight.to_numpy(),
            equal_nan=True,
        )
        for column in ["age", "egfr", "baseline_scr_mg_dl"]:
            np.testing.assert_allclose(
                features[column].to_numpy(),
                source[column].astype(float).to_numpy(),
            )
        for column in BINARY_FEATURES:
            self.assertTrue(
                (features[column].to_numpy() == source[column].astype(bool).astype(int).to_numpy()).all()
            )
        for column in CATEGORICAL_FEATURES:
            self.assertTrue((features[column] == source[column].astype(str)).all())

    def test_preprocessing_pipeline_imputes_and_encodes_like_notebook(self):
        features = self.dataset["features"]

        prepared = make_preprocessor(scale=False).fit_transform(features)
        self.assertEqual(prepared.shape, (1359, 29))
        self.assertFalse(pd.isna(prepared).any())

        numeric_imputer = (
            make_preprocessor(scale=True)
            .fit(features)
            .named_transformers_["num"]
            .named_steps["imputer"]
        )
        self.assertAlmostEqual(
            float(numeric_imputer.statistics_[1]),
            float(features["weight"].median()),
        )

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

        self.assertEqual(metadata["feature_set_version"], "2.0.0")
        self.assertEqual(metadata["rows"], 1359)
        self.assertEqual(metadata["feature_count"], 19)
        self.assertEqual(metadata["feature_columns"], FEATURE_COLUMNS)
        self.assertIn("CA_AKI_Analysis.ipynb", metadata["feature_policy"])
        self.assertEqual(metadata["target"]["column"], "target_cin")
        self.assertEqual(metadata["target"]["source"], "cin_general")
        self.assertEqual(metadata["target"]["positives"], 161)
        self.assertEqual(metadata["severity"]["classes"], SEVERITY_CLASSES)
        self.assertEqual(
            metadata["severity"]["counts"],
            {"no_cin": 1198, "cin_non_severe": 135, "cin_severe": 26},
        )
        self.assertEqual(metadata["risk_tiers"]["thresholds"]["low_upper"], 0.05)
        self.assertEqual(
            metadata["preprocessing"]["numeric_features"], NUMERIC_FEATURES
        )
        self.assertEqual(
            metadata["preprocessing"]["categorical_features"],
            CATEGORICAL_FEATURES,
        )
        self.assertEqual(metadata["preprocessing"]["min_plausible_weight_kg"], 30)
        self.assertEqual(metadata["preprocessing"]["implausible_weight_count"], 12)
        self.assertIn(
            "contrast_volume_ml", metadata["excluded_from_features"]
        )
        temporal = metadata["temporal_validation"]
        self.assertEqual(temporal["cutoff_year"], 2023)
        self.assertEqual(temporal["train_rows"], 871)
        self.assertEqual(temporal["train_positives"], 101)
        self.assertEqual(temporal["test_rows"], 488)
        self.assertEqual(temporal["test_positives"], 60)
        self.assertEqual(metadata["date_range"]["min"], "2020-01-07")
        self.assertEqual(metadata["date_range"]["max"], "2026-01-11")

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

            self.assertEqual(len(features), 1359)
            self.assertEqual(len(targets), 1359)
            self.assertEqual(
                list(targets.columns),
                ["patient_id", "target_cin", "severity_label", "ct_date"],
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

    def test_pre_ct_input_normalizes_to_training_features(self):
        source = self.clean.head(5).reset_index(drop=True)
        raw_style = source[PRE_CT_INPUT_COLUMNS].copy()
        raw_style["sex"] = raw_style["sex"].map({"male": 1, "female": 2})
        for column in BINARY_FEATURES:
            raw_style[column] = raw_style[column].map({True: "Yes", False: "No"})

        self.assertTrue(validate_pre_ct_data(raw_style).empty)
        normalized = normalize_pre_ct_input(raw_style)
        inferred_features = engineer_features(normalized)
        expected_features = engineer_features(source)

        pd.testing.assert_frame_equal(inferred_features, expected_features)

    def test_pre_ct_input_accepts_numeric_yes_no_values(self):
        source = self.clean.head(5).reset_index(drop=True)
        raw_style = source[PRE_CT_INPUT_COLUMNS].copy()
        raw_style["sex"] = raw_style["sex"].map({"male": "male", "female": "female"})
        for column in BINARY_FEATURES:
            raw_style[column] = raw_style[column].astype(int)

        self.assertTrue(validate_pre_ct_data(raw_style).empty)
        normalized = normalize_pre_ct_input(raw_style)
        inferred_features = engineer_features(normalized)
        expected_features = engineer_features(source)

        pd.testing.assert_frame_equal(inferred_features, expected_features)

    def test_pre_ct_engineer_features_needs_no_post_ct_columns(self):
        source = self.clean.head(3)[PRE_CT_INPUT_COLUMNS].copy()
        normalized = normalize_pre_ct_input(source)
        features = engineer_features(normalized)
        self.assertEqual(features.shape, (3, 19))
        self.assertFalse(features.isna().any().any())

        normalized.loc[0, "weight"] = 20.0
        features = engineer_features(normalized)
        self.assertTrue(np.isnan(features.loc[0, "weight"]))
        self.assertFalse(features.drop(columns=["weight"]).isna().any().any())


if __name__ == "__main__":
    unittest.main()
