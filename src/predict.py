import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.build_dataset import (
    FEATURE_SET_VERSION,
    RISK_TIER_THRESHOLDS,
    SEVERITY_CLASSES,
    engineer_features,
    normalize_pre_ct_input,
)
from src.model import (
    DEFAULT_FLAG_THRESHOLD,
    assign_risk_tiers,
)
from src.validate import (
    ValidationError,
    validate_pre_ct_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY_ARTIFACT = PROJECT_ROOT / "models" / "best_binary_model.joblib"
DEFAULT_SEVERITY_ARTIFACT = PROJECT_ROOT / "models" / "best_3class_model.joblib"

PREDICTION_COLUMNS = [
    "patient_id",
    "cin_probability",
    "risk_tier",
    "high_risk_flag",
    "flag_threshold",
    "model_name",
    "feature_set_version",
]


def load_binary_artifact(path=DEFAULT_BINARY_ARTIFACT):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Binary model artifact not found: {path}")
    artifact = joblib.load(path)
    required = {"model", "feature_columns", "model_name"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValidationError(
            f"Invalid binary model artifact: {path}"
        )
    return artifact


def load_severity_artifact(path=DEFAULT_SEVERITY_ARTIFACT):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Severity model artifact not found: {path}")
    artifact = joblib.load(path)
    required = {"model", "feature_columns", "model_name"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValidationError(
            f"Invalid severity model artifact: {path}"
        )
    classes = artifact.get("classes", SEVERITY_CLASSES)
    if len(classes) != len(SEVERITY_CLASSES):
        raise ValidationError(
            "Severity artifact classes do not match expected 3-class schema"
        )
    return artifact


def _reject_invalid_rows(frame, strict):
    issues = validate_pre_ct_data(frame.copy(), source_sheet="pre_ct_input")
    errors = issues[issues["severity"] == "error"]
    if errors.empty:
        return frame, issues, []

    source_rows = errors["source_row_number"].astype(int).unique().tolist()
    invalid_positions = [row_number - 2 for row_number in source_rows]
    invalid_positions = [
        position for position in invalid_positions
        if 0 <= position < len(frame)
    ]
    invalid_count = len(invalid_positions)

    if strict:
        details = []
        for _, issue in errors.head(10).iterrows():
            details.append(
                f"row {int(issue['source_row_number'])}: "
                f"{issue['column_name']} ({issue['issue_code']})"
            )
        raise ValidationError(
            f"{invalid_count} invalid pre-CT row(s): " + "; ".join(details)
        )

    keep_positions = [
        position for position in range(len(frame))
        if position not in invalid_positions
    ]
    valid_frame = frame.iloc[keep_positions].copy()
    return valid_frame, issues, invalid_positions


def _model_probabilities(model, features):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    raise ValidationError("Binary model artifact does not support predict_proba")


def predict_pre_ct_data(data, binary_artifact=None, severity_artifact=None,
                        binary_artifact_path=DEFAULT_BINARY_ARTIFACT,
                        severity_artifact_path=DEFAULT_SEVERITY_ARTIFACT,
                        include_severity=False, flag_threshold=None,
                        strict=False):
    if not isinstance(data, pd.DataFrame):
        raise ValidationError("Inference input must be a pandas DataFrame")

    frame = data.copy()
    if "source_row_number" in frame.columns:
        frame = frame.drop(columns=["source_row_number"])

    valid_frame, issues, invalid_positions = _reject_invalid_rows(
        frame, strict=strict
    )
    if binary_artifact is None:
        binary_artifact = load_binary_artifact(binary_artifact_path)

    severity_columns = None
    if include_severity and severity_artifact is None:
        severity_artifact = load_severity_artifact(severity_artifact_path)

    threshold = (
        float(flag_threshold)
        if flag_threshold is not None
        else float(binary_artifact.get("flag_threshold", DEFAULT_FLAG_THRESHOLD))
    )
    tier_thresholds = dict(
        binary_artifact.get("risk_tier_thresholds", RISK_TIER_THRESHOLDS)
    )
    low_upper = float(tier_thresholds["low_upper"])
    medium_upper = float(tier_thresholds["medium_upper"])

    if len(valid_frame) == 0:
        predictions = pd.DataFrame(columns=PREDICTION_COLUMNS)
        if include_severity:
            predictions["experimental_severity"] = pd.Series(dtype="object")
        return {
            "predictions": predictions,
            "issues": issues,
            "rows_scored": 0,
            "rows_rejected": int(len(invalid_positions)),
        }

    normalized = normalize_pre_ct_input(valid_frame)
    features = engineer_features(normalized)
    binary_columns = list(binary_artifact["feature_columns"])
    missing_binary = [
        column for column in binary_columns if column not in features.columns
    ]
    if missing_binary:
        raise ValidationError(
            "Model expects missing engineered features: "
            + ", ".join(missing_binary)
        )
    binary_input = features[binary_columns]
    if binary_input.isna().any().any():
        raise ValidationError(
            "Engineered inference features contain missing values"
        )

    binary_proba = _model_probabilities(binary_artifact["model"], binary_input)[:, 1]
    binary_proba = np.clip(np.asarray(binary_proba, dtype=float), 0.0, 1.0)
    tiers = assign_risk_tiers(binary_proba, low_upper, medium_upper).to_numpy()
    flags = binary_proba >= threshold

    predictions = pd.DataFrame({
        "patient_id": normalized["patient_id"].astype(str).to_numpy(),
        "cin_probability": binary_proba,
        "risk_tier": tiers,
        "high_risk_flag": flags,
        "flag_threshold": threshold,
        "model_name": str(binary_artifact["model_name"]),
        "feature_set_version": str(
            binary_artifact.get("feature_set_version", FEATURE_SET_VERSION)
        ),
    })

    if include_severity:
        severity_columns = list(severity_artifact["feature_columns"])
        missing_severity = [
            column for column in severity_columns
            if column not in features.columns
        ]
        if missing_severity:
            raise ValidationError(
                "Severity model expects missing engineered features: "
                + ", ".join(missing_severity)
            )
        severity_input = features[severity_columns]
        if severity_input.isna().any().any():
            raise ValidationError(
                "Engineered severity inference features contain missing values"
            )
        classes = list(severity_artifact.get("classes", SEVERITY_CLASSES))
        encoded = severity_artifact["model"].predict(severity_input)
        predictions["experimental_severity"] = [
            classes[int(index)] for index in encoded
        ]

    predictions = predictions.reset_index(drop=True)
    return {
        "predictions": predictions,
        "issues": issues,
        "rows_scored": int(len(predictions)),
        "rows_rejected": int(len(invalid_positions)),
    }


def predict_file(input_path, output_path, binary_artifact=None,
                 severity_artifact=None,
                 binary_artifact_path=DEFAULT_BINARY_ARTIFACT,
                 severity_artifact_path=DEFAULT_SEVERITY_ARTIFACT,
                 include_severity=False, flag_threshold=None, strict=False,
                 issues_output=None):
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Inference input not found: {input_path}")

    data = pd.read_csv(input_path)
    result = predict_pre_ct_data(
        data,
        binary_artifact=binary_artifact,
        severity_artifact=severity_artifact,
        binary_artifact_path=binary_artifact_path,
        severity_artifact_path=severity_artifact_path,
        include_severity=include_severity,
        flag_threshold=flag_threshold,
        strict=strict,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result["predictions"].to_csv(output_path, index=False)

    if issues_output is not None and not result["issues"].empty:
        issues_path = Path(issues_output)
        issues_path.parent.mkdir(parents=True, exist_ok=True)
        result["issues"].to_csv(issues_path, index=False)

    result["output_file"] = str(output_path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score new pre-CT patient records for CIN risk"
    )
    parser.add_argument("--input", required=True, help="Pre-CT patient CSV")
    parser.add_argument("--output", required=True, help="Predictions CSV")
    parser.add_argument(
        "--binary-artifact", default=str(DEFAULT_BINARY_ARTIFACT)
    )
    parser.add_argument(
        "--severity-artifact", default=str(DEFAULT_SEVERITY_ARTIFACT)
    )
    parser.add_argument(
        "--include-severity", action="store_true",
        help="Add optional experimental 3-class severity output",
    )
    parser.add_argument(
        "--flag-threshold", type=float, default=None,
        help="Override high-risk flag threshold (default from artifact)",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Reject entire batch if any row fails validation",
    )
    parser.add_argument(
        "--issues-output", default=None,
        help="Optional CSV path for row-level validation issues",
    )
    args = parser.parse_args(argv)

    try:
        result = predict_file(
            args.input,
            args.output,
            binary_artifact_path=args.binary_artifact,
            severity_artifact_path=args.severity_artifact,
            include_severity=args.include_severity,
            flag_threshold=args.flag_threshold,
            strict=args.strict,
            issues_output=args.issues_output,
        )
    except (ValidationError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if result["rows_rejected"]:
        print(
            f"Rejected {result['rows_rejected']} invalid row(s); "
            f"see validation issues for details",
            file=sys.stderr,
        )
    print(f"Scored {result['rows_scored']} row(s) successfully")
    print(f"Predictions saved to: {result['output_file']}")
    if args.issues_output and not result["issues"].empty:
        print(f"Validation issues saved to: {args.issues_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
