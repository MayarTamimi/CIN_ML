import argparse
import io
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

from src.build_dataset import PRE_CT_INPUT_COLUMNS
from src.predict import (
    load_binary_artifact,
    load_severity_artifact,
    predict_pre_ct_data,
)
from src.validate import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = PROJECT_ROOT / "frontend" / "index.html"
EXAMPLE_INPUT_FILE = PROJECT_ROOT / "examples" / "pre_ct_input.csv"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SUPPORTED_UPLOAD_SUFFIXES = {".xlsx", ".xlsm", ".csv"}


def build_patient_frame(payload):
    if not isinstance(payload, dict):
        raise ValueError("Patient payload must be a JSON object")
    row = {column: payload.get(column) for column in PRE_CT_INPUT_COLUMNS}
    return pd.DataFrame([row], columns=PRE_CT_INPUT_COLUMNS)


def read_uploaded_frame(filename, content):
    if not content:
        raise ValueError("Uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 20 MB limit")
    if not filename:
        raise ValueError("Uploaded filename is missing")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        raise ValueError(
            "Unsupported file type. Upload an .xlsx, .xlsm, or .csv file."
        )
    try:
        if suffix == ".csv":
            return pd.read_csv(io.BytesIO(content))
        return pd.read_excel(io.BytesIO(content), engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"Could not read the uploaded {suffix} file: {exc}") from exc


def _frame_records(frame):
    if frame is None or frame.empty:
        return []
    return json.loads(frame.to_json(orient="records"))


def _print_result(payload):
    print(
        f"Scored {payload['rows_scored']} row(s); "
        f"rejected {payload['rows_rejected']} row(s)",
        flush=True,
    )
    if payload["predictions"]:
        print(pd.DataFrame(payload["predictions"]).to_string(index=False), flush=True)
    else:
        print("No valid rows were scored.", flush=True)
    if payload["issues"]:
        print(f"Validation issues: {len(payload['issues'])}", flush=True)


def score_frame(frame, include_severity=False, binary_artifact=None,
                severity_artifact=None):
    binary_artifact = binary_artifact or load_binary_artifact()
    if include_severity:
        severity_artifact = severity_artifact or load_severity_artifact()
    else:
        severity_artifact = None

    result = predict_pre_ct_data(
        frame,
        binary_artifact=binary_artifact,
        severity_artifact=severity_artifact,
        include_severity=include_severity,
    )
    payload = {
        "rows_scored": int(result["rows_scored"]),
        "rows_rejected": int(result["rows_rejected"]),
        "predictions": _frame_records(result["predictions"]),
        "issues": _frame_records(result["issues"]),
    }
    _print_result(payload)
    return payload


def predict_patient(payload, include_severity=False, binary_artifact=None,
                    severity_artifact=None):
    return score_frame(
        build_patient_frame(payload),
        include_severity=include_severity,
        binary_artifact=binary_artifact,
        severity_artifact=severity_artifact,
    )


def predict_upload(filename, content, include_severity=False,
                   binary_artifact=None, severity_artifact=None):
    return score_frame(
        read_uploaded_frame(filename, content),
        include_severity=include_severity,
        binary_artifact=binary_artifact,
        severity_artifact=severity_artifact,
    )


def build_template_bytes():
    if EXAMPLE_INPUT_FILE.exists():
        sample = pd.read_csv(EXAMPLE_INPUT_FILE)
        frame = sample.reindex(columns=PRE_CT_INPUT_COLUMNS).head(1)
    else:
        frame = pd.DataFrame(columns=PRE_CT_INPUT_COLUMNS)
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()


class FrontendHandler(BaseHTTPRequestHandler):
    server_version = "CINFrontend/1.0"

    def _send_bytes(self, status, body, content_type, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status, message):
        self._send_json(status, {"error": message})

    def _read_body(self):
        content_length = self.headers.get("Content-Length")
        if content_length is None:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(content_length)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length header")
        if length > MAX_UPLOAD_BYTES:
            raise ValueError("Request exceeds the 20 MB limit")
        return self.rfile.read(length)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/admin", "/admin/"):
            try:
                html = FRONTEND_HTML.read_bytes()
            except OSError:
                self._send_error_json(500, "Frontend HTML file was not found")
                return
            self._send_bytes(
                200,
                html,
                "text/html; charset=utf-8",
                {"Cache-Control": "no-store"},
            )
            return
        if parsed.path == "/api/health":
            artifact = self.server.binary_artifact
            self._send_json(200, {
                "status": "ok",
                "model_name": artifact.get("model_name"),
                "feature_set_version": artifact.get("feature_set_version"),
            })
            return
        if parsed.path == "/api/template":
            try:
                template = build_template_bytes()
            except Exception as exc:
                self._send_error_json(500, f"Could not build template: {exc}")
                return
            self._send_bytes(
                200,
                template,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                {
                    "Content-Disposition": (
                        'attachment; filename="cin_pre_ct_template.xlsx"'
                    )
                },
            )
            return
        self._send_error_json(404, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/predict":
                body = self._read_body()
                try:
                    data = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError("Invalid JSON request body") from exc
                if not isinstance(data, dict):
                    raise ValueError("Request body must be a JSON object")
                patient = data.get("patient")
                if not isinstance(patient, dict):
                    raise ValueError("Missing patient object")
                result = predict_patient(
                    patient,
                    include_severity=bool(data.get("include_severity", False)),
                    binary_artifact=self.server.binary_artifact,
                    severity_artifact=self.server.severity_artifact,
                )
                self._send_json(200, result)
                return

            if parsed.path == "/api/predict-file":
                body = self._read_body()
                filename = unquote(self.headers.get("X-Filename", ""))
                query = parse_qs(parsed.query)
                include_severity = (
                    query.get("include_severity", ["0"])[0].lower()
                    in {"1", "true", "yes"}
                )
                result = predict_upload(
                    filename,
                    body,
                    include_severity=include_severity,
                    binary_artifact=self.server.binary_artifact,
                    severity_artifact=self.server.severity_artifact,
                )
                self._send_json(200, result)
                return

            self._send_error_json(404, "Not found")
        except (ValidationError, ValueError) as exc:
            self._send_error_json(400, str(exc))
        except Exception as exc:
            traceback.print_exc()
            self._send_error_json(500, f"Unexpected server error: {exc}")


class CinFrontendServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, binary_artifact=None,
                 severity_artifact=None):
        self.binary_artifact = binary_artifact or load_binary_artifact()
        self.severity_artifact = severity_artifact or load_severity_artifact()
        super().__init__(server_address, FrontendHandler)


def create_server(host="127.0.0.1", port=8000, binary_artifact=None,
                  severity_artifact=None):
    return CinFrontendServer(
        (host, port),
        binary_artifact=binary_artifact,
        severity_artifact=severity_artifact,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the simple CIN risk prediction frontend"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    try:
        server = create_server(args.host, args.port)
    except (OSError, FileNotFoundError, ValidationError) as exc:
        print(f"Error starting frontend: {exc}", file=sys.stderr)
        return 1

    host, port = server.server_address[:2]
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"CIN frontend running at http://{display_host}:{port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping frontend...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
