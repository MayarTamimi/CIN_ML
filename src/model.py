import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.build_dataset import (
    SEVERITY_CLASSES,
    build_ml_dataset,
)
from src.validate import assert_leakage_safe_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "models"

DEFAULT_SEED = 42
DEFAULT_N_SPLITS = 5
DEFAULT_N_REPEATS = 2
DEFAULT_INNER_SPLITS = 3
DEFAULT_BOOTSTRAP = 200
DEFAULT_FLAG_THRESHOLD = 0.5
MAX_CALIBRATION_ECE = 0.10


def _safe_div(numerator, denominator):
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def expected_calibration_error(y_true, y_proba, n_bins=10):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    bins = np.minimum((y_proba * n_bins).astype(int), n_bins - 1)
    error = 0.0
    total = len(y_true)
    for bin_index in range(n_bins):
        mask = bins == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        mean_prob = float(y_proba[mask].mean())
        observed = float(y_true[mask].mean())
        error += abs(mean_prob - observed) * (count / total)
    return float(error)


def binary_metrics(y_true, y_proba, high_threshold, medium_low_threshold,
                   flag_threshold=DEFAULT_FLAG_THRESHOLD):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)

    def threshold_stats(threshold):
        predicted = y_proba >= threshold
        tp = int(np.sum(predicted & (y_true == 1)))
        fp = int(np.sum(predicted & (y_true == 0)))
        fn = int(np.sum(~predicted & (y_true == 1)))
        tn = int(np.sum(~predicted & (y_true == 0)))
        return {
            "precision": _safe_div(tp, tp + fp),
            "sensitivity": _safe_div(tp, tp + fn),
            "specificity": _safe_div(tn, tn + fp),
        }

    high_stats = threshold_stats(high_threshold)
    flag_stats = threshold_stats(flag_threshold)

    return {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "ece": expected_calibration_error(y_true, y_proba),
        "precision_at_high": high_stats["precision"],
        "sensitivity_at_high": high_stats["sensitivity"],
        "specificity_at_high": high_stats["specificity"],
        "precision_at_flag": flag_stats["precision"],
        "sensitivity_at_flag": flag_stats["sensitivity"],
        "specificity_at_flag": flag_stats["specificity"],
    }


def multiclass_metrics(y_true, y_pred, classes):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    labels = list(range(len(classes)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    total = int(matrix.sum())
    recalls = []
    precisions = []
    f1s = []
    result = {}

    for index, name in enumerate(classes):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum()) - tp
        fp = int(matrix[:, index].sum()) - tp
        recall = _safe_div(tp, tp + fn)
        precision = _safe_div(tp, tp + fp)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(f1)
        result[f"{name}_recall"] = recall
        result[f"{name}_precision"] = precision
        result[f"{name}_f1"] = f1

    support = matrix.sum(axis=1)
    weighted_f1 = float(
        sum(f1 * count for f1, count in zip(f1s, support)) / total
    ) if total else 0.0

    result.update({
        "macro_f1": float(np.mean(f1s)),
        "weighted_f1": weighted_f1,
        "balanced_accuracy": float(np.mean(recalls)),
        "accuracy": _safe_div(int(np.trace(matrix)), total),
    })
    return result


def assign_risk_tiers(y_proba, low_upper, medium_upper):
    y_proba = np.asarray(y_proba, dtype=float)
    tiers = np.where(
        y_proba < low_upper,
        "low",
        np.where(y_proba < medium_upper, "medium", "high"),
    )
    return pd.Series(tiers, dtype="object")


def tier_analysis(y_true, y_proba, low_upper, medium_upper):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    tiers = assign_risk_tiers(y_proba, low_upper, medium_upper)
    results = []
    total = len(y_true)
    for tier in ["low", "medium", "high"]:
        mask = tiers == tier
        count = int(mask.sum())
        positives = int(y_true[mask].sum()) if count else 0
        results.append({
            "tier": tier,
            "count": count,
            "share": _safe_div(count, total),
            "mean_predicted_risk": float(y_proba[mask].mean()) if count else 0.0,
            "observed_cin_rate": _safe_div(positives, count),
            "positives": positives,
        })
    return results


def bootstrap_confidence_interval(y_true, y_proba, metric_fn,
                                  n_boot=DEFAULT_BOOTSTRAP,
                                  seed=DEFAULT_SEED):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        sample_true = y_true[indices]
        positives = int(sample_true.sum())
        if positives == 0 or positives == n:
            continue
        values.append(float(metric_fn(sample_true, y_proba[indices])))
    if not values:
        return [None, None]
    lower = float(np.percentile(values, 2.5))
    upper = float(np.percentile(values, 97.5))
    return [lower, upper]


def _make_binary_logistic_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight=None,
            max_iter=2000,
            random_state=DEFAULT_SEED,
        )),
    ])


def _make_multiclass_logistic_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=DEFAULT_SEED,
        )),
    ])


def _make_unweighted_random_forest(max_depth=None):
    return RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=2,
        max_depth=max_depth,
        class_weight=None,
        random_state=DEFAULT_SEED,
        n_jobs=-1,
    )


def _make_calibrated_random_forest():
    return CalibratedClassifierCV(
        _make_unweighted_random_forest(max_depth=4),
        method="sigmoid",
        cv=3,
    )


def binary_model_specs():
    return [
        {
            "name": "prevalence_baseline",
            "kind": "prevalence",
            "columns": None,
            "estimator": None,
            "param_grid": None,
        },
        {
            "name": "clinical_baseline",
            "kind": "model",
            "columns": ["baseline_scr_mg_dl", "egfr"],
            "estimator": _make_binary_logistic_pipeline,
            "param_grid": None,
        },
        {
            "name": "logistic_regression",
            "kind": "model",
            "columns": None,
            "estimator": _make_binary_logistic_pipeline,
            "param_grid": {"clf__alpha": [1.0, 10.0]},
        },
        {
            "name": "random_forest",
            "kind": "model",
            "columns": None,
            "estimator": lambda: _make_unweighted_random_forest(),
            "param_grid": {
                "max_depth": [4, 8],
            },
        },
        {
            "name": "random_forest_calibrated",
            "kind": "model",
            "columns": None,
            "estimator": _make_calibrated_random_forest,
            "param_grid": None,
        },
        {
            "name": "hist_gradient_boosting",
            "kind": "model",
            "columns": None,
            "estimator": lambda: HistGradientBoostingClassifier(
                max_iter=100,
                class_weight=None,
                random_state=DEFAULT_SEED,
            ),
            "param_grid": {
                "max_depth": [2, 3],
            },
        },
    ]


def multiclass_model_specs():
    return [
        {
            "name": "majority_baseline",
            "kind": "majority",
            "columns": None,
            "estimator": None,
            "param_grid": None,
        },
        {
            "name": "logistic_regression",
            "kind": "model",
            "columns": None,
            "estimator": _make_multiclass_logistic_pipeline,
            "param_grid": {"clf__alpha": [1.0, 10.0]},
        },
        {
            "name": "random_forest",
            "kind": "model",
            "columns": None,
            "estimator": lambda: RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=DEFAULT_SEED,
                n_jobs=-1,
            ),
            "param_grid": {
                "max_depth": [4, 8],
            },
        },
        {
            "name": "hist_gradient_boosting",
            "kind": "model",
            "columns": None,
            "estimator": lambda: HistGradientBoostingClassifier(
                max_iter=100,
                class_weight="balanced",
                random_state=DEFAULT_SEED,
            ),
            "param_grid": {
                "max_depth": [2, 3],
            },
        },
    ]


def _fit_split(spec, X_train, y_train, inner_splits, seed, task):
    columns = spec["columns"] or list(X_train.columns)
    if spec["kind"] == "prevalence":
        return None, columns, float(np.mean(y_train))
    if spec["kind"] == "majority":
        return None, columns, int(np.bincount(y_train).argmax())

    estimator = spec["estimator"]()
    X_train = X_train[columns]
    param_grid = spec["param_grid"]
    if param_grid:
        scoring = "average_precision" if task == "binary" else "f1_macro"
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=seed,
        )
        search = GridSearchCV(
            estimator,
            param_grid=param_grid,
            scoring=scoring,
            cv=inner_cv,
            refit=True,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        return search.best_estimator_, columns, search.best_params_

    estimator.fit(X_train, y_train)
    return estimator, columns, {}


def _evaluate_binary(X, y, specs, n_splits, n_repeats, inner_splits, seed,
                     low_upper, medium_upper):
    y = np.asarray(y).astype(int)
    n = len(y)
    outer = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=seed,
    )
    splits = list(outer.split(X, y))

    results = {}
    for spec in specs:
        oof = np.full((n_repeats, n), np.nan)
        for split_index, (train_index, test_index) in enumerate(splits):
            repeat_index = split_index // n_splits
            model, columns, extra = _fit_split(
                spec,
                X.iloc[train_index],
                y[train_index],
                inner_splits,
                seed,
                "binary",
            )
            if spec["kind"] == "prevalence":
                probability = np.full(len(test_index), extra)
            else:
                probability = model.predict_proba(
                    X.iloc[test_index][columns]
                )[:, 1]
            oof[repeat_index, test_index] = probability

        repeat_metrics = []
        for repeat_index in range(n_repeats):
            repeat_metrics.append(binary_metrics(
                y,
                oof[repeat_index],
                high_threshold=medium_upper,
                medium_low_threshold=low_upper,
            ))
        results[spec["name"]] = {
            "spec": spec,
            "oof": oof,
            "repeat_metrics": repeat_metrics,
            "summary": _summarize_metrics(repeat_metrics),
        }
    return results, splits


def _evaluate_multiclass(X, y, specs, n_splits, n_repeats, inner_splits, seed):
    y = np.asarray(y).astype(int)
    n = len(y)
    outer = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=seed,
    )
    splits = list(outer.split(X, y))

    results = {}
    for spec in specs:
        oof = np.zeros((n_repeats, n), dtype=int)
        for split_index, (train_index, test_index) in enumerate(splits):
            repeat_index = split_index // n_splits
            model, columns, extra = _fit_split(
                spec,
                X.iloc[train_index],
                y[train_index],
                inner_splits,
                seed,
                "multiclass",
            )
            if spec["kind"] == "majority":
                prediction = np.full(len(test_index), extra)
            else:
                prediction = model.predict(X.iloc[test_index][columns])
            oof[repeat_index, test_index] = prediction

        repeat_metrics = []
        for repeat_index in range(n_repeats):
            repeat_metrics.append(multiclass_metrics(
                y,
                oof[repeat_index],
                SEVERITY_CLASSES,
            ))
        results[spec["name"]] = {
            "spec": spec,
            "oof": oof,
            "repeat_metrics": repeat_metrics,
            "summary": _summarize_metrics(repeat_metrics),
        }
    return results, splits


def _summarize_metrics(repeat_metrics):
    summary = {}
    for key in repeat_metrics[0]:
        values = np.array([metrics[key] for metrics in repeat_metrics], dtype=float)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return summary


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _finalize_model(spec, X, y, inner_splits, seed, task, output_path):
    if spec["kind"] in {"prevalence", "majority"}:
        return None, {"columns": None, "params": None, "baseline": spec["kind"]}
    model, columns, params = _fit_split(
        spec, X, y, inner_splits, seed, task
    )
    artifact = {
        "model_name": spec["name"],
        "model": model,
        "feature_columns": columns,
        "params": params,
    }
    joblib.dump(artifact, output_path)
    return artifact, {"columns": columns, "params": params}


def run_modeling(dataset=None, output_dir=OUTPUT_DIR, n_splits=DEFAULT_N_SPLITS,
                 n_repeats=DEFAULT_N_REPEATS, inner_splits=DEFAULT_INNER_SPLITS,
                 bootstrap=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED):
    if dataset is None:
        dataset = build_ml_dataset()

    X = dataset["features"]
    y_binary = dataset["target_cin"].to_numpy()
    y_multiclass = dataset["severity_label"].map(
        {name: index for index, name in enumerate(SEVERITY_CLASSES)}
    ).to_numpy()
    metadata = dataset["metadata"]
    assert_leakage_safe_features(X.columns)

    low_upper = metadata["risk_tiers"]["thresholds"]["low_upper"]
    medium_upper = metadata["risk_tiers"]["thresholds"]["medium_upper"]

    binary_results, _ = _evaluate_binary(
        X, y_binary, binary_model_specs(),
        n_splits, n_repeats, inner_splits, seed,
        low_upper, medium_upper,
    )
    multiclass_results, _ = _evaluate_multiclass(
        X, y_multiclass, multiclass_model_specs(),
        n_splits, n_repeats, inner_splits, seed,
    )

    calibrated_candidates = [
        name for name, result in binary_results.items()
        if result["summary"]["ece"]["mean"] <= MAX_CALIBRATION_ECE
    ]
    if not calibrated_candidates:
        calibrated_candidates = list(binary_results)
    best_binary_name = max(
        calibrated_candidates,
        key=lambda name: binary_results[name]["summary"]["pr_auc"]["mean"],
    )
    best_multiclass_name = max(
        multiclass_results,
        key=lambda name: multiclass_results[name]["summary"]["macro_f1"]["mean"],
    )

    best_binary_oof = binary_results[best_binary_name]["oof"][0]
    best_binary_ci = {
        "pr_auc": bootstrap_confidence_interval(
            y_binary, best_binary_oof,
            average_precision_score, n_boot=bootstrap, seed=seed,
        ),
        "roc_auc": bootstrap_confidence_interval(
            y_binary, best_binary_oof,
            roc_auc_score, n_boot=bootstrap, seed=seed,
        ),
        "brier": bootstrap_confidence_interval(
            y_binary, best_binary_oof,
            brier_score_loss, n_boot=bootstrap, seed=seed,
        ),
    }
    best_tiers = tier_analysis(
        y_binary, best_binary_oof, low_upper, medium_upper
    )

    best_multiclass_oof = multiclass_results[best_multiclass_name]["oof"][0]
    confusion = confusion_matrix(
        y_multiclass, best_multiclass_oof,
        labels=list(range(len(SEVERITY_CLASSES))),
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    binary_artifact, binary_final = _finalize_model(
        binary_results[best_binary_name]["spec"],
        X, y_binary, inner_splits, seed, "binary",
        output_dir / "best_binary_model.joblib",
    )
    multiclass_artifact, multiclass_final = _finalize_model(
        multiclass_results[best_multiclass_name]["spec"],
        X, y_multiclass, inner_splits, seed, "multiclass",
        output_dir / "best_3class_model.joblib",
    )

    metrics_payload = {
        "feature_set_version": metadata["feature_set_version"],
        "feature_columns": list(X.columns),
        "rows": int(len(X)),
        "target": metadata["target"],
        "risk_tiers": metadata["risk_tiers"],
        "evaluation": {
            "n_splits": n_splits,
            "n_repeats": n_repeats,
            "inner_splits": inner_splits,
            "bootstrap": bootstrap,
            "seed": seed,
            "binary_scoring": "average_precision",
            "multiclass_scoring": "f1_macro",
            "nested_cv": True,
            "flag_threshold": DEFAULT_FLAG_THRESHOLD,
            "max_calibration_ece": MAX_CALIBRATION_ECE,
        },
        "binary_models": {
            name: result["summary"]
            for name, result in binary_results.items()
        },
        "binary_best_model": {
            "name": best_binary_name,
            "final": binary_final,
            "bootstrap_ci": best_binary_ci,
            "tier_analysis_repeat0": best_tiers,
            "artifact": (
                str(output_dir / "best_binary_model.joblib")
                if binary_artifact is not None else None
            ),
        },
        "multiclass_models": {
            name: result["summary"]
            for name, result in multiclass_results.items()
        },
        "multiclass_best_model": {
            "name": best_multiclass_name,
            "final": multiclass_final,
            "classes": SEVERITY_CLASSES,
            "confusion_matrix_repeat0": confusion.tolist(),
            "artifact": (
                str(output_dir / "best_3class_model.joblib")
                if multiclass_artifact is not None else None
            ),
        },
    }

    metrics_file = output_dir / "metrics.json"
    metrics_file.write_text(
        json.dumps(_to_jsonable(metrics_payload), indent=2),
        encoding="utf-8",
    )
    metrics_payload["metrics_file"] = str(metrics_file)
    return metrics_payload


def _print_summary(payload):
    print("Modeling completed successfully!")
    print("Best binary model:", payload["binary_best_model"]["name"])
    print("Best 3-class model:", payload["multiclass_best_model"]["name"])
    print()
    print("Binary model comparison (PR-AUC mean +/- std):")
    for name, summary in payload["binary_models"].items():
        pr_auc = summary["pr_auc"]
        roc_auc = summary["roc_auc"]
        print(
            f"  {name}: PR-AUC {pr_auc['mean']:.4f} +/- {pr_auc['std']:.4f} "
            f"| ROC-AUC {roc_auc['mean']:.4f} +/- {roc_auc['std']:.4f}"
        )
    print()
    print("Best binary model details:")
    best = payload["binary_best_model"]
    summary = payload["binary_models"][best["name"]]
    for key in [
        "pr_auc", "roc_auc", "brier", "ece",
        "sensitivity_at_high", "specificity_at_high", "precision_at_high",
        "sensitivity_at_flag", "specificity_at_flag", "precision_at_flag",
    ]:
        metric = summary[key]
        print(f"  {key}: {metric['mean']:.4f} +/- {metric['std']:.4f}")
    print("  bootstrap 95% CIs (repeat 0 OOF):")
    for key, interval in best["bootstrap_ci"].items():
        print(f"    {key}: [{interval[0]:.4f}, {interval[1]:.4f}]")
    print("  risk tier analysis (repeat 0 OOF):")
    for row in best["tier_analysis_repeat0"]:
        print(
            f"    {row['tier']}: n={row['count']} "
            f"({row['share']:.1%}), observed CIN={row['observed_cin_rate']:.1%}, "
            f"mean predicted={row['mean_predicted_risk']:.1%}"
        )
    print()
    print("3-class model comparison (macro F1 mean +/- std):")
    for name, summary in payload["multiclass_models"].items():
        macro = summary["macro_f1"]
        balanced = summary["balanced_accuracy"]
        print(
            f"  {name}: macro F1 {macro['mean']:.4f} +/- {macro['std']:.4f} "
            f"| balanced accuracy {balanced['mean']:.4f} +/- {balanced['std']:.4f}"
        )
    print("Best 3-class model confusion matrix (repeat 0, rows=true):")
    for class_name, row in zip(
        payload["multiclass_best_model"]["classes"],
        payload["multiclass_best_model"]["confusion_matrix_repeat0"],
    ):
        print(f"  {class_name}: {row}")
    print("Metrics saved to:", payload["metrics_file"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    parser.add_argument("--inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    payload = run_modeling(
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        inner_splits=args.inner_splits,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    _print_summary(payload)


if __name__ == "__main__":
    main()
