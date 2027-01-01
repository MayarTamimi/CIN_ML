import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.transform import INPUT_FILE, transform_with_issues

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_SECRET_KEY", "test-key")
os.environ.setdefault("SUPABASE_BUCKET", "test-bucket")

import numpy as np
import pandas as pd

from src.load import (
    _to_json_safe,
    clear_batch_data,
    count_rejected_rows,
    get_batch,
    insert_chunked,
    load_batch,
    load_clean_rows,
    update_batch,
)
from src.pipeline import run_pipeline
from src.transform import transform_with_issues

COLUMNS = [
    "patient_id",
    "age",
    "ct_date",
    "sex",
    "weight",
    "egfr",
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
    "contrast_volume_ml",
    "baseline_scr_mg_dl",
    "earliest_post_ct_creatinine",
    "peak_creatinine_24_96h",
    "cin_general_criteria",
    "kdigo_criteria",
    "pc_aki_manual",
    "prior_kidney_transplant",
    "discharge_scr_mg_dl",
    "persistent_renal_dysfunction_day30",
    "death_within_30_days",
    "new_rrt_dialysis_within_30_days",
    "make30",
]

BASE_ROW = {
    "patient_id": "1",
    "age": 50,
    "ct_date": "2026-01-01",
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
    "contrast_volume_ml": 100.0,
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
    row = dict(BASE_ROW)
    row.update(overrides)
    return row


def transform_rows(rows):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "extracted.csv"
        pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
        return transform_with_issues(path)


class TransformTests(unittest.TestCase):

    def test_normalizes_types_and_derives_features(self):
        rows = [
            make_row(
                patient_id="1",
                sex=1,
                diabetes="yes",
                hypertension="No",
                baseline_scr_mg_dl=1.0,
                peak_creatinine_24_96h=1.1,
                earliest_post_ct_creatinine=1.05,
            ),
            make_row(
                patient_id="2",
                sex=2,
                baseline_scr_mg_dl=1.0,
                peak_creatinine_24_96h=1.6,
                cin_general_criteria="CIN",
                kdigo_criteria="AKI",
            ),
            make_row(
                patient_id="3",
                sex=2,
                baseline_scr_mg_dl=1.0,
                peak_creatinine_24_96h=1.0,
                cin_general_criteria="CIN",
                kdigo_criteria="AKI",
            ),
        ]

        clean, issues = transform_rows(rows)

        self.assertEqual(len(clean), 3)
        self.assertEqual(clean["source_row_number"].tolist(), [2, 3, 4])
        self.assertTrue(clean.loc[0, "diabetes"])
        self.assertFalse(clean.loc[0, "hypertension"])
        self.assertEqual(clean.loc[0, "sex"], "male")
        self.assertEqual(clean.loc[1, "sex"], "female")
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(clean["ct_date"]))
        self.assertAlmostEqual(clean.loc[1, "creatinine_ratio"], 1.6)
        self.assertAlmostEqual(clean.loc[1, "creatinine_delta"], 0.6)
        self.assertFalse(clean.loc[0, "derived_cin"])
        self.assertTrue(clean.loc[1, "derived_cin"])
        self.assertTrue(clean.loc[1, "cin_label_agreement"])
        self.assertFalse(clean.loc[2, "cin_label_agreement"])
        self.assertFalse(clean.loc[2, "kdigo_label_agreement"])

        self.assertEqual(len(issues), 2)
        self.assertEqual(
            set(issues["issue_code"]),
            {"cin_label_mismatch", "kdigo_label_mismatch"},
        )
        self.assertTrue((issues["severity"] == "warning").all())

    def test_rejects_rows_missing_pre_ct_fields_and_records_issues(self):
        rows = [
            make_row(patient_id="10"),
            make_row(patient_id="11", egfr=None),
            make_row(patient_id="12", weight=None),
            make_row(
                patient_id="13",
                egfr=None,
                baseline_scr_mg_dl=None,
            ),
        ]

        clean, issues = transform_rows(rows)

        self.assertEqual(clean["patient_id"].tolist(), ["10"])
        self.assertEqual(clean["source_row_number"].tolist(), [2])
        self.assertEqual(len(issues), 4)
        self.assertEqual(set(issues["issue_code"]), {"missing_value"})
        self.assertTrue((issues["severity"] == "error").all())
        self.assertEqual(
            sorted(issues["source_row_number"].tolist()),
            [3, 4, 5, 5],
        )
        self.assertEqual(count_rejected_rows(issues), 3)
    def test_rows_missing_post_ct_fields_are_kept(self):
        # NEW: post-CT / manual-label columns must never remove a patient.
        rows = [
            make_row(patient_id="20", pc_aki_manual=None),
            make_row(patient_id="21", earliest_post_ct_creatinine=None),
            make_row(
                patient_id="22",
                pc_aki_manual=None,
                earliest_post_ct_creatinine=None,
            ),
        ]

        clean, issues = transform_rows(rows)

        self.assertEqual(clean["patient_id"].tolist(), ["20", "21", "22"])
        self.assertNotIn("missing_value", set(issues["issue_code"]))
        self.assertEqual(count_rejected_rows(issues), 0)
        self.assertTrue(pd.isna(clean.loc[0, "pc_aki_manual"]))
        self.assertTrue(pd.isna(clean.loc[1, "earliest_post_ct_creatinine"]))

    def test_cin_and_kdigo_use_different_thresholds(self):
        # NEW: CIN rule   = delta >= 0.5 or ratio >= 1.25
        #      KDIGO rule = delta >= 0.3 or ratio >= 1.5
        rows = [
            # delta 0.4, ratio 1.2 -> KDIGO yes, CIN no
            make_row(
                patient_id="30",
                baseline_scr_mg_dl=2.0,
                peak_creatinine_24_96h=2.4,
                cin_general_criteria="No CIN",
                kdigo_criteria="AKI",
            ),
            # delta 0.12, ratio 1.3 -> CIN yes (ratio), KDIGO no
            make_row(
                patient_id="31",
                baseline_scr_mg_dl=0.4,
                peak_creatinine_24_96h=0.52,
                cin_general_criteria="CIN",
                kdigo_criteria="No AKI",
            ),
        ]

        clean, issues = transform_rows(rows)

        self.assertFalse(clean.loc[0, "derived_cin"])
        self.assertTrue(clean.loc[1, "derived_cin"])
        self.assertTrue(clean["cin_label_agreement"].all())
        self.assertTrue(clean["kdigo_label_agreement"].all())
        self.assertEqual(len(issues), 0)

    def test_implausible_weight_is_logged_and_not_changed(self):
        # NEW: weight < 30 kg is only a warning. The value stays as it is.
        rows = [
            make_row(patient_id="40", weight=20.0),
            make_row(patient_id="41", weight=70.0),
        ]

        clean, issues = transform_rows(rows)

        self.assertEqual(clean["weight"].tolist(), [20.0, 70.0])
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues.loc[0, "issue_code"], "implausible_weight")
        self.assertEqual(issues.loc[0, "severity"], "warning")
        self.assertEqual(issues.loc[0, "source_id"], "40")
        self.assertEqual(issues.loc[0, "raw_value"], 20.0)
        self.assertEqual(count_rejected_rows(issues), 0)

    @unittest.skipUnless(
        INPUT_FILE.exists(),
        "needs local data/extracted/cin_data.csv (run src.extract first)",
    )
    def test_real_extracted_dataset(self):
        clean, issues = transform_with_issues()

        self.assertEqual(len(clean), 1359)
        self.assertEqual(len(clean.columns), 38)
        self.assertEqual(int(clean["cin_general"].sum()), 161)
        self.assertEqual(count_rejected_rows(issues), 0)
        self.assertEqual(
            issues["issue_code"].value_counts().to_dict(),
            {"implausible_weight": 12, "kdigo_label_mismatch": 6},
        )
        self.assertTrue(clean["cin_label_agreement"].all())
        self.assertIn("source_row_number", clean.columns)
        self.assertEqual(clean["source_row_number"].min(), 2)


class LoadHelperTests(unittest.TestCase):

    def test_to_json_safe(self):
        self.assertIsNone(_to_json_safe(None))
        self.assertIsNone(_to_json_safe(float("nan")))
        self.assertEqual(
            _to_json_safe(pd.Timestamp("2026-01-01")),
            "2026-01-01T00:00:00",
        )
        self.assertEqual(_to_json_safe(np.int64(5)), 5)
        self.assertEqual(_to_json_safe({"a": 1}), {"a": 1})

    def test_count_rejected_rows_counts_distinct_error_rows(self):
        issues = pd.DataFrame({
            "source_row_number": [3, 3, 4, 5],
            "severity": ["error", "error", "error", "warning"],
        })
        self.assertEqual(count_rejected_rows(issues), 2)

    def test_insert_chunked_splits_records(self):
        fake = MagicMock()
        records = [{"a": i} for i in range(5)]
        with patch("src.load.supabase", fake):
            inserted = insert_chunked("tbl", records, chunk_size=2)

        self.assertEqual(inserted, 5)
        self.assertEqual(fake.table.call_count, 3)
        self.assertEqual(
            fake.table.return_value.insert.call_count, 3
        )

    def test_clear_batch_data_deletes_from_all_tables(self):
        fake = MagicMock()
        with patch("src.load.supabase", fake):
            clear_batch_data("bid")

        tables = [call.args[0] for call in fake.table.call_args_list]
        self.assertEqual(
            tables,
            ["cin_patients", "raw_ct_rows", "data_quality_issues"],
        )
        delete = fake.table.return_value.delete.return_value
        self.assertEqual(delete.eq.call_count, 3)
        delete.eq.assert_called_with("batch_id", "bid")

    def test_get_batch_raises_when_missing(self):
        fake = MagicMock()
        fake.table.return_value.select.return_value.eq.return_value \
            .execute.return_value.data = []
        with patch("src.load.supabase", fake):
            with self.assertRaises(ValueError):
                get_batch("bid")

    def test_update_batch_builds_payload(self):
        fake = MagicMock()
        with patch("src.load.supabase", fake):
            payload = update_batch(
                "bid",
                status="completed",
                rows_read=10,
                rows_loaded=8,
                rows_rejected=2,
                error_message=None,
                completed=True,
            )

        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["rows_read"], 10)
        self.assertEqual(payload["rows_loaded"], 8)
        self.assertEqual(payload["rows_rejected"], 2)
        self.assertIsNone(payload["error_message"])
        self.assertIsNotNone(payload["completed_at"])
        fake.table.assert_called_with("ingestion_batches")
        fake.table.return_value.update.return_value.eq.assert_called_with(
            "batch_id", "bid"
        )

    def test_load_clean_rows_builds_records(self):
        clean_df = pd.DataFrame([{
            "source_row_number": 2,
            "patient_id": "1",
            "age": 50,
            "ct_date": pd.Timestamp("2026-01-01"),
            "sex": "male",
            "diabetes": True,
            "weight": 80.0,
        }])

        with patch("src.load.insert_chunked", return_value=1) as mock_insert:
            count = load_clean_rows("bid", clean_df)

        self.assertEqual(count, 1)
        args = mock_insert.call_args.args
        self.assertEqual(args[0], "cin_patients")
        record = args[1][0]
        self.assertEqual(record["batch_id"], "bid")
        self.assertEqual(record["source_sheet"], "Sheet1")
        self.assertEqual(record["ct_date"], "2026-01-01")
        self.assertIs(record["diabetes"], True)

    def test_load_batch_marks_failed_on_error(self):
        with patch("src.load.get_batch"), \
                patch("src.load.update_batch") as mock_update, \
                patch("src.load.clear_batch_data"), \
                patch("src.load.transform_with_issues") as mock_transform, \
                patch("src.load.load_raw_rows", side_effect=RuntimeError("boom")), \
                patch("src.load.load_clean_rows"), \
                patch("src.load.load_quality_issues"), \
                patch("src.load.count_rejected_rows"):
            mock_transform.return_value = (pd.DataFrame(), pd.DataFrame())
            with self.assertRaises(RuntimeError):
                load_batch("bid")

        calls = [call.kwargs for call in mock_update.call_args_list]
        self.assertEqual(calls[0]["status"], "processing")
        self.assertEqual(calls[-1]["status"], "failed")
        self.assertEqual(calls[-1]["error_message"], "boom")


class PipelineTests(unittest.TestCase):

    def _ml_patches(self):
        return {
            "ml_dataset": {
                "metadata": {
                    "feature_set_version": "2.0.0",
                    "rows": 1,
                    "feature_count": 19,
                    "target": {"positives": 0},
                }
            },
            "ml_files": {
                "features_file": "features.csv",
                "targets_file": "targets.csv",
                "manifest_file": "manifest.json",
                "dataset_sha256": "hash",
            },
        }

    def test_run_pipeline_registers_uploads_and_loads(self):
        data = self._ml_patches()
        with patch("src.pipeline.register_batch", return_value="new-bid") as mock_reg, \
                patch("src.pipeline.upload_source_file") as mock_upload, \
                patch("src.pipeline.extract_data", return_value="raw") as mock_extract, \
                patch("src.pipeline.save_extracted") as mock_save_ext, \
                patch(
                    "src.pipeline.transform_with_issues",
                    return_value=("clean", "issues"),
                ) as mock_transform, \
                patch("src.pipeline.save_transformed") as mock_save_tr, \
                patch(
                    "src.pipeline.load_batch",
                    return_value={"batch_id": "new-bid"},
                ) as mock_load, \
                patch(
                    "src.pipeline.build_ml_dataset",
                    return_value=data["ml_dataset"],
                ) as mock_build_ml, \
                patch(
                    "src.pipeline.save_ml_dataset",
                    return_value=data["ml_files"],
                ) as mock_save_ml:
            summary = run_pipeline()

        mock_reg.assert_called_once()
        mock_upload.assert_called_once_with("new-bid")
        mock_extract.assert_called_once()
        mock_save_ext.assert_called_once_with("raw")
        mock_transform.assert_called_once()
        mock_save_tr.assert_called_once_with("clean")
        mock_load.assert_called_once_with("new-bid", "clean", "issues")
        mock_build_ml.assert_called_once_with("clean")
        mock_save_ml.assert_called_once_with(data["ml_dataset"])
        self.assertEqual(summary["batch_id"], "new-bid")
        self.assertEqual(
            summary["ml_dataset"],
            {
                "feature_set_version": "2.0.0",
                "rows": 1,
                "features": 19,
                "target_positives": 0,
                "features_file": "features.csv",
                "targets_file": "targets.csv",
                "manifest_file": "manifest.json",
                "dataset_sha256": "hash",
            },
        )

    def test_run_pipeline_existing_batch_skips_register_and_upload(self):
        data = self._ml_patches()
        with patch("src.pipeline.register_batch") as mock_reg, \
                patch("src.pipeline.upload_source_file") as mock_upload, \
                patch("src.pipeline.extract_data", return_value="raw"), \
                patch("src.pipeline.save_extracted"), \
                patch(
                    "src.pipeline.transform_with_issues",
                    return_value=("clean", "issues"),
                ), \
                patch("src.pipeline.save_transformed"), \
                patch(
                    "src.pipeline.load_batch",
                    return_value={"batch_id": "existing"},
                ) as mock_load, \
                patch(
                    "src.pipeline.build_ml_dataset",
                    return_value=data["ml_dataset"],
                ), \
                patch(
                    "src.pipeline.save_ml_dataset",
                    return_value=data["ml_files"],
                ):
            run_pipeline(batch_id="existing", upload=False)

        mock_reg.assert_not_called()
        mock_upload.assert_not_called()
        mock_load.assert_called_once_with("existing", "clean", "issues")

    def test_run_pipeline_can_skip_ml_export(self):
        with patch("src.pipeline.register_batch") as mock_reg, \
                patch("src.pipeline.upload_source_file") as mock_upload, \
                patch("src.pipeline.extract_data", return_value="raw"), \
                patch("src.pipeline.save_extracted"), \
                patch(
                    "src.pipeline.transform_with_issues",
                    return_value=("clean", "issues"),
                ), \
                patch("src.pipeline.save_transformed"), \
                patch(
                    "src.pipeline.load_batch",
                    return_value={"batch_id": "existing"},
                ), \
                patch("src.pipeline.build_ml_dataset") as mock_build_ml, \
                patch("src.pipeline.save_ml_dataset") as mock_save_ml:
            summary = run_pipeline(
                batch_id="existing",
                upload=False,
                export_ml=False,
            )

        mock_reg.assert_not_called()
        mock_upload.assert_not_called()
        mock_build_ml.assert_not_called()
        mock_save_ml.assert_not_called()
        self.assertNotIn("ml_dataset", summary)


if __name__ == "__main__":
    unittest.main()
