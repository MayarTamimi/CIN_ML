import io
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("SUPABASE_URL", "https://example.supabase.co")
os.environ.setdefault("SUPABASE_SECRET_KEY", "test-key")
os.environ.setdefault("SUPABASE_BUCKET", "test-bucket")

import pandas as pd

from src.build_dataset import BINARY_FEATURES, PRE_CT_INPUT_COLUMNS
from src.frontend import (
    build_patient_frame,
    create_server,
    read_uploaded_frame,
)
from src.predict import (
    DEFAULT_BINARY_ARTIFACT,
    DEFAULT_SEVERITY_ARTIFACT,
)

EXAMPLE_INPUT = Path(__file__).resolve().parent.parent / "examples" / "pre_ct_input.csv"


class FrontendHelperTests(unittest.TestCase):

    def test_build_patient_frame_uses_expected_columns(self):
        payload = {column: None for column in PRE_CT_INPUT_COLUMNS}
        payload["patient_id"] = "TEST-1"
        frame = build_patient_frame(payload)
        self.assertEqual(list(frame.columns), PRE_CT_INPUT_COLUMNS)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "patient_id"], "TEST-1")

    def test_read_uploaded_frame_supports_csv_and_xlsx(self):
        sample = pd.read_csv(EXAMPLE_INPUT).head(2)

        csv_frame = read_uploaded_frame(
            "patients.csv", sample.to_csv(index=False).encode("utf-8")
        )
        self.assertEqual(len(csv_frame), 2)
        self.assertEqual(list(csv_frame.columns), list(sample.columns))

        buffer = io.BytesIO()
        sample.to_excel(buffer, index=False, engine="openpyxl")
        xlsx_frame = read_uploaded_frame("patients.xlsx", buffer.getvalue())
        self.assertEqual(len(xlsx_frame), 2)
        self.assertEqual(list(xlsx_frame.columns), list(sample.columns))

    def test_read_uploaded_frame_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            read_uploaded_frame("patients.txt", b"data")
        with self.assertRaises(ValueError):
            read_uploaded_frame("patients.csv", b"")
        with self.assertRaises(ValueError):
            read_uploaded_frame("patients.xlsx", b"not-an-excel-file")


class FrontendServerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = create_server("127.0.0.1", 0)
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True
        )
        cls.thread.start()
        host, port = cls.server.server_address[:2]
        cls.base_url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _request(self, path, method="GET", data=None, headers=None):
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers or {},
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.read(), response.headers
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc.headers

    def _sample_patient(self):
        sample = pd.read_csv(EXAMPLE_INPUT).iloc[0]
        payload = {}
        for column in PRE_CT_INPUT_COLUMNS:
            value = sample[column]
            if hasattr(value, "item"):
                value = value.item()
            payload[column] = value
        return payload

    def test_serves_frontend_and_health(self):
        status, body, headers = self._request("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn(b"CIN Risk Prediction", body)

        status, body, _ = self._request("/api/health")
        self.assertEqual(status, 200)
        health = json.loads(body)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["feature_set_version"], "2.0.0")
        self.assertEqual(health["model_name"], "random_forest_calibrated")

    def test_serves_admin_view(self):
        status, body, headers = self._request("/admin")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn(b"Admin view", body)
        self.assertIn(b"admin-mode", body)

    def test_template_download_contains_required_columns(self):
        status, body, headers = self._request("/api/template")
        self.assertEqual(status, 200)
        self.assertIn("spreadsheetml", headers["Content-Type"])
        frame = pd.read_excel(io.BytesIO(body), engine="openpyxl")
        self.assertEqual(list(frame.columns), PRE_CT_INPUT_COLUMNS)
        self.assertEqual(len(frame), 1)

    def test_single_patient_prediction(self):
        payload = {
            "patient": self._sample_patient(),
            "include_severity": True,
        }
        status, body, _ = self._request(
            "/api/predict",
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["rows_scored"], 1)
        self.assertEqual(result["rows_rejected"], 0)
        self.assertEqual(result["issues"], [])
        self.assertEqual(len(result["predictions"]), 1)

        prediction = result["predictions"][0]
        self.assertEqual(prediction["patient_id"], "SAMPLE-001")
        self.assertGreaterEqual(prediction["cin_probability"], 0.0)
        self.assertLessEqual(prediction["cin_probability"], 1.0)
        self.assertEqual(prediction["model_name"], "random_forest_calibrated")
        self.assertEqual(prediction["feature_set_version"], "2.0.0")
        self.assertIn("experimental_severity", prediction)
        self.assertIn(
            prediction["experimental_severity"],
            {"no_cin", "cin_non_severe", "cin_severe"},
        )

    def test_invalid_single_patient_is_reported(self):
        payload = self._sample_patient()
        payload["age"] = 999
        status, body, _ = self._request(
            "/api/predict",
            method="POST",
            data=json.dumps({
                "patient": payload,
                "include_severity": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["rows_scored"], 0)
        self.assertEqual(result["rows_rejected"], 1)
        self.assertEqual(result["predictions"], [])
        self.assertEqual(result["issues"][0]["issue_code"], "out_of_range")

    def test_excel_upload_prediction(self):
        sample = pd.read_csv(EXAMPLE_INPUT).head(2)
        buffer = io.BytesIO()
        sample.to_excel(buffer, index=False, engine="openpyxl")

        status, body, _ = self._request(
            "/api/predict-file?include_severity=1",
            method="POST",
            data=buffer.getvalue(),
            headers={
                "Content-Type": "application/octet-stream",
                "X-Filename": quote("patients.xlsx"),
            },
        )
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["rows_scored"], 2)
        self.assertEqual(result["rows_rejected"], 0)
        self.assertEqual(len(result["predictions"]), 2)
        self.assertIn("experimental_severity", result["predictions"][0])

    def test_excel_upload_accepts_numeric_binary_values_and_blank_weight(self):
        sample = pd.read_csv(EXAMPLE_INPUT).head(2).copy()
        for column in BINARY_FEATURES:
            sample[column] = sample[column].map(
                {"Yes": 1, "No": 0, True: 1, False: 0}
            )
        sample.loc[0, "weight"] = None
        buffer = io.BytesIO()
        sample.to_excel(buffer, index=False, engine="openpyxl")

        status, body, _ = self._request(
            "/api/predict-file?include_severity=1",
            method="POST",
            data=buffer.getvalue(),
            headers={
                "Content-Type": "application/octet-stream",
                "X-Filename": quote("demo_patients.xlsx"),
            },
        )
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["rows_scored"], 2)
        self.assertEqual(result["rows_rejected"], 0)
        self.assertEqual(result["issues"], [])
        self.assertEqual(len(result["predictions"]), 2)

    def test_upload_error_returns_bad_request(self):
        status, body, _ = self._request(
            "/api/predict-file",
            method="POST",
            data=b"hello",
            headers={
                "Content-Type": "application/octet-stream",
                "X-Filename": "patients.txt",
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("Unsupported file type", json.loads(body)["error"])

    def test_artifacts_exist_for_frontend_startup(self):
        self.assertTrue(DEFAULT_BINARY_ARTIFACT.exists())
        self.assertTrue(DEFAULT_SEVERITY_ARTIFACT.exists())


if __name__ == "__main__":
    unittest.main()
