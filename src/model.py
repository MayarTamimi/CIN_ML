import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.build_dataset import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_SET_VERSION,
    NUMERIC_FEATURES,
    SEVERITY_CLASSES,
    build_ml_dataset,
    temporal_train_mask,
)
from src.validate import assert_leakage_safe_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "models"

DEFAULT_SEED = 42
DEFAULT_N_SPLITS = 5
DEFAULT_N_REPEATS = 2
DEFAULT_INNER_SPLITS = 3
DEFAULT_BOOTSTRAP = 200
DEFAULT_IMPORTANCE_REPEATS = 10
DEFAULT_FLAG_THRESHOLD = 0.15
MAX_CALIBRATION_ECE = 0.10
THRESHOLD_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.50]
MODELING_REFERENCE = "CA_AKI_Analysis.ipynb"

NOTEBOOK_LR_PARAMS = {
    "alpha": 10.0,
    "class_weight": "balanced",
}
NOTEBOOK_RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 10,
    "min_samples_split": 30,
    "class_weight": "balanced",
}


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


def threshold_analysis(y_true, y_proba, thresholds=None):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), 0.0, 1.0)
    thresholds = list(thresholds or THRESHOLD_GRID)
    total = len(y_true)
    results = []
    for threshold in thresholds:
        predicted = y_proba >= threshold
        tp = int(np.sum(predicted & (y_true == 1)))
        fp = int(np.sum(predicted & (y_true == 0)))
        fn = int(np.sum(~predicted & (y_true == 1)))
        tn = int(np.sum(~predicted & (y_true == 0)))
        sensitivity = _safe_div(tp, tp + fn)
        specificity = _safe_div(tn, tn + fp)
        precision = _safe_div(tp, tp + fp)
        flagged = tp + fp
        results.append({
            "threshold": float(threshold),
            "flagged_count": flagged,
            "flag_rate": _safe_div(flagged, total),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "youden_j": sensitivity + specificity - 1.0,
        })
    return results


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


def make_preprocessor(scale=False, columns=None):
    columns = list(columns or FEATURE_COLUMNS)
    numeric_cols = [column for column in NUMERIC_FEATURES if column in columns]
    binary_cols = [column for column in BINARY_FEATURES if column in columns]
    categorical_cols = [
        column for column in CATEGORICAL_FEATURES if column in columns
    ]
    transformers = []
    if numeric_cols:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(numeric_steps), numeric_cols))
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))
    if categorical_cols:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ))
    return ColumnTransformer(transformers)


def make_model_pipeline(estimator, columns=None, scale=False):
    return Pipeline([
        ("prep", make_preprocessor(scale=scale, columns=columns)),
        ("clf", estimator),
    ])


def _make_binary_logistic_pipeline(columns=None, alpha=1.0, class_weight=None):
    return make_model_pipeline(
        LogisticRegression(
            alpha=alpha,
            class_weight=class_weight,
            max_iter=2000,
            random_state=DEFAULT_SEED,
        ),
        columns=columns,
        scale=True,
    )


def _make_decision_tree_pipeline(columns=None):
    return make_model_pipeline(
        DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=DEFAULT_SEED,
        ),
        columns=columns,
        scale=False,
    )


def _make_random_forest_pipeline(
    columns=None, n_estimators=300, max_depth=10, min_samples_leaf=1,
    min_samples_split=30, class_weight="balanced",
):
    return make_model_pipeline(
        RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=DEFAULT_SEED,
            n_jobs=-1,
        ),
        columns=columns,
        scale=False,
    )


def _make_calibrated_random_forest(columns=None):
    return make_model_pipeline(
        CalibratedClassifierCV(
            RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=1,
                max_depth=10,
                min_samples_split=30,
                class_weight="balanced",
                random_state=DEFAULT_SEED,
                n_jobs=-1,
            ),
            method="sigmoid",
            cv=3,
        ),
        columns=columns,
        scale=False,
    )


def _make_hist_gradient_boosting_pipeline(columns=None, class_weight=None):
    return make_model_pipeline(
        HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=2,
            class_weight=class_weight,
            random_state=DEFAULT_SEED,
        ),
        columns=columns,
        scale=False,
    )


def _make_calibrated_hist_gradient_boosting(columns=None):
    return make_model_pipeline(
        CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_iter=100,
                max_depth=2,
                class_weight=None,
                random_state=DEFAULT_SEED,
            ),
            method="sigmoid",
            cv=3,
        ),
        columns=columns,
        scale=False,
    )


def _make_multiclass_logistic_pipeline(columns=None):
    return make_model_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=DEFAULT_SEED,
        ),
        columns=columns,
        scale=True,
    )


def _make_multiclass_random_forest_pipeline(columns=None):
    return _make_random_forest_pipeline(
        columns=columns,
        n_estimators=100,
        min_samples_leaf=2,
        class_weight="balanced",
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
            "estimator": lambda columns=None: _make_binary_logistic_pipeline(
                columns=columns,
                alpha=NOTEBOOK_LR_PARAMS["alpha"],
                class_weight=NOTEBOOK_LR_PARAMS["class_weight"],
            ),
            "param_grid": None,
        },
        {
            "name": "decision_tree",
            "kind": "model",
            "columns": None,
            "estimator": _make_decision_tree_pipeline,
            "param_grid": None,
        },
        {
            "name": "random_forest",
            "kind": "model",
            "columns": None,
            "estimator": _make_random_forest_pipeline,
            "param_grid": None,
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
            "estimator": _make_hist_gradient_boosting_pipeline,
            "param_grid": {
                "clf__max_depth": [2, 3],
            },
        },
        {
            "name": "hist_gradient_boosting_calibrated",
            "kind": "model",
            "columns": None,
            "estimator": _make_calibrated_hist_gradient_boosting,
            "param_grid": None,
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
            "param_grid": {"clf__alpha": [0.1, 1.0, 10.0]},
        },
        {
            "name": "random_forest",
            "kind": "model",
            "columns": None,
            "estimator": _make_multiclass_random_forest_pipeline,
            "param_grid": None,
        },
        {
            "name": "hist_gradient_boosting",
            "kind": "model",
            "columns": None,
            "estimator": lambda columns=None: _make_hist_gradient_boosting_pipeline(
                columns=columns,
                class_weight="balanced",
            ),
            "param_grid": {
                "clf__max_depth": [2, 3],
            },
        },
    ]


def _fit_split(spec, X_train, y_train, inner_splits, seed, task):
    columns = spec["columns"] or list(X_train.columns)
    if spec["kind"] == "prevalence":
        return None, columns, float(np.mean(y_train))
    if spec["kind"] == "majority":
        return None, columns, int(np.bincount(y_train).argmax())

    estimator = spec["estimator"](columns)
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
                     low_upper, medium_upper,
                     flag_threshold=DEFAULT_FLAG_THRESHOLD):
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
                flag_threshold=flag_threshold,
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


def evaluate_temporal_validation(X, y, ct_date, specs, cutoff_year,
                                  inner_splits, seed, low_upper, medium_upper,
                                  flag_threshold=DEFAULT_FLAG_THRESHOLD):
    y = np.asarray(y).astype(int)
    train_mask = temporal_train_mask(ct_date, cutoff_year).to_numpy()
    train_positions = np.flatnonzero(train_mask)
    test_positions = np.flatnonzero(~train_mask)
    X_train = X.iloc[train_positions]
    X_test = X.iloc[test_positions]
    y_train = y[train_positions]
    y_test = y[test_positions]

    results = {}
    for spec in specs:
        model, columns, params = _fit_split(
            spec, X_train, y_train, inner_splits, seed, "binary"
        )
        if spec["kind"] == "prevalence":
            probability = np.full(len(test_positions), float(params))
            fitted_params = {}
        else:
            probability = model.predict_proba(X_test[columns])[:, 1]
            fitted_params = params
        results[spec["name"]] = {
            "params": fitted_params,
            "metrics": binary_metrics(
                y_test,
                probability,
                high_threshold=medium_upper,
                medium_low_threshold=low_upper,
                flag_threshold=flag_threshold,
            ),
            "tier_analysis": tier_analysis(
                y_test, probability, low_upper, medium_upper
            ),
        }

    return {
        "cutoff_year": int(cutoff_year),
        "train_rows": int(len(train_positions)),
        "train_positives": int(y_train.sum()),
        "train_prevalence": _safe_div(int(y_train.sum()), len(y_train)),
        "test_rows": int(len(test_positions)),
        "test_positives": int(y_test.sum()),
        "test_prevalence": _safe_div(int(y_test.sum()), len(y_test)),
        "models": results,
    }


def compute_permutation_importance(model, X, y, n_repeats=DEFAULT_IMPORTANCE_REPEATS,
                                   seed=DEFAULT_SEED, scoring="roc_auc"):
    result = permutation_importance(
        model,
        X,
        np.asarray(y).astype(int),
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    rows = []
    for index, column in enumerate(X.columns):
        rows.append({
            "feature": column,
            "importance_mean": float(result.importances_mean[index]),
            "importance_std": float(result.importances_std[index]),
        })
    rows.sort(key=lambda row: row["importance_mean"], reverse=True)
    return rows


def _cleaned_encoded_feature_names(model):
    if not isinstance(model, Pipeline):
        return []
    prep = model.named_steps.get("prep")
    if prep is None or not hasattr(prep, "get_feature_names_out"):
        return []
    names = [str(name) for name in prep.get_feature_names_out()]
    return [name.split("__", 1)[1] if "__" in name else name for name in names]


def extract_logistic_coefficients(model):
    if not isinstance(model, Pipeline):
        return None
    clf = model.named_steps.get("clf")
    if not isinstance(clf, LogisticRegression):
        return None
    names = _cleaned_encoded_feature_names(model)
    coefficients = clf.coef_[0]
    rows = [
        {
            "feature": name,
            "coefficient": float(coefficient),
            "odds_ratio": float(np.exp(coefficient)),
        }
        for name, coefficient in zip(names, coefficients)
    ]
    rows.sort(key=lambda row: abs(row["coefficient"]), reverse=True)
    return rows


def extract_tree_feature_importance(model):
    if not isinstance(model, Pipeline):
        return None
    clf = model.named_steps.get("clf")
    if not hasattr(clf, "feature_importances_"):
        return None
    names = _cleaned_encoded_feature_names(model)
    rows = [
        {
            "feature": name,
            "importance": float(importance),
        }
        for name, importance in zip(names, clf.feature_importances_)
    ]
    rows.sort(key=lambda row: row["importance"], reverse=True)
    return rows


def _build_notebook_reference_model(kind, X, y_binary, seed):
    if kind == "logistic_regression":
        model = make_model_pipeline(
            LogisticRegression(
                max_iter=2000,
                random_state=seed,
                **NOTEBOOK_LR_PARAMS,
            ),
            columns=list(X.columns),
            scale=True,
        )
    elif kind == "random_forest":
        model = make_model_pipeline(
            RandomForestClassifier(
                min_samples_leaf=1,
                random_state=seed,
                n_jobs=-1,
                **NOTEBOOK_RF_PARAMS,
            ),
            columns=list(X.columns),
            scale=False,
        )
    else:
        raise ValueError(f"Unknown notebook reference model: {kind}")
    model.fit(X, y_binary)
    return model


def build_explainability(X, y_binary, binary_artifact, importance_repeats,
                         seed):
    if binary_artifact is None:
        return None
    columns = list(binary_artifact["feature_columns"])
    final_model = binary_artifact["model"]
    y_binary = np.asarray(y_binary).astype(int)

    permutation_payload = {
        "scope": "full_dataset_final_model",
        "scoring": "roc_auc",
        "n_repeats": int(importance_repeats),
        "features": compute_permutation_importance(
            final_model,
            X[columns],
            y_binary,
            n_repeats=importance_repeats,
            seed=seed,
            scoring="roc_auc",
        ),
    }

    lr_reference = _build_notebook_reference_model(
        "logistic_regression", X, y_binary, seed
    )
    rf_reference = _build_notebook_reference_model(
        "random_forest", X, y_binary, seed
    )
    return {
        "reference_notebook": MODELING_REFERENCE,
        "permutation_importance": permutation_payload,
        "logistic_regression_coefficients": {
            "params": NOTEBOOK_LR_PARAMS,
            "features": extract_logistic_coefficients(lr_reference),
        },
        "random_forest_feature_importance": {
            "params": NOTEBOOK_RF_PARAMS,
            "features": extract_tree_feature_importance(rf_reference),
        },
    }


def run_feature_ablation(X, y, base_spec, n_splits, inner_splits, seed,
                         low_upper, medium_upper,
                         flag_threshold=DEFAULT_FLAG_THRESHOLD,
                         n_repeats=DEFAULT_N_REPEATS):
    if base_spec["kind"] != "model":
        return {"status": "skipped", "reason": "baseline model is not feature-based"}
    if base_spec["columns"] is not None:
        return {
            "status": "skipped",
            "reason": "best model uses a fixed feature subset",
        }

    baseline_result, _ = _evaluate_binary(
        X, y, [dict(base_spec)], n_splits, n_repeats, inner_splits, seed,
        low_upper, medium_upper, flag_threshold=flag_threshold,
    )
    baseline_summary = baseline_result[base_spec["name"]]["summary"]

    variants = {
        "without_ct_indication_onehot": [
            column for column in X.columns
            if not column.startswith("ct_indication_")
        ],
    }
    experiments = {}
    for name, columns in variants.items():
        variant_spec = dict(base_spec)
        variant_spec["name"] = name
        variant_spec["columns"] = None
        variant_result, _ = _evaluate_binary(
            X[columns], y, [variant_spec], n_splits, n_repeats, inner_splits,
            seed, low_upper, medium_upper, flag_threshold=flag_threshold,
        )
        summary = variant_result[name]["summary"]
        experiments[name] = {
            "feature_count": int(len(columns)),
            "dropped_columns": [
                column for column in X.columns if column not in columns
            ],
            "summary": summary,
            "delta_pr_auc": (
                summary["pr_auc"]["mean"] - baseline_summary["pr_auc"]["mean"]
            ),
            "delta_ece": (
                summary["ece"]["mean"] - baseline_summary["ece"]["mean"]
            ),
            "cv_favorable": bool(
                summary["pr_auc"]["mean"] > baseline_summary["pr_auc"]["mean"]
                and summary["ece"]["mean"] <= MAX_CALIBRATION_ECE
            ),
        }

    return {
        "status": "completed",
        "n_repeats": int(n_repeats),
        "baseline": {
            "name": base_spec["name"],
            "feature_count": int(X.shape[1]),
            "summary": baseline_summary,
        },
        "variants": experiments,
    }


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


def _finalize_model(spec, X, y, inner_splits, seed, task, output_path,
                    artifact_metadata=None):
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
        "task": task,
        "feature_set_version": FEATURE_SET_VERSION,
    }
    if artifact_metadata:
        artifact.update(artifact_metadata)
    joblib.dump(artifact, output_path)
    return artifact, {"columns": columns, "params": params}


def run_modeling(dataset=None, output_dir=OUTPUT_DIR, n_splits=DEFAULT_N_SPLITS,
                 n_repeats=DEFAULT_N_REPEATS, inner_splits=DEFAULT_INNER_SPLITS,
                 bootstrap=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED,
                 importance_repeats=DEFAULT_IMPORTANCE_REPEATS,
                 flag_threshold=DEFAULT_FLAG_THRESHOLD,
                 enable_feature_ablation=True):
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
        low_upper, medium_upper, flag_threshold=flag_threshold,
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
    best_thresholds = threshold_analysis(
        y_binary, best_binary_oof, THRESHOLD_GRID
    )

    ct_date = dataset.get("ct_date")
    if ct_date is not None:
        temporal_validation = evaluate_temporal_validation(
            X, y_binary, ct_date, binary_model_specs(),
            metadata.get("temporal_validation", {}).get("cutoff_year", 2023),
            inner_splits, seed, low_upper, medium_upper,
            flag_threshold=flag_threshold,
        )
        temporal_validation["selected_model_name"] = best_binary_name
        temporal_validation["selected_model"] = (
            temporal_validation["models"].get(best_binary_name)
        )
    else:
        temporal_validation = {
            "status": "skipped",
            "reason": "dataset has no ct_date metadata",
        }

    if enable_feature_ablation:
        feature_ablation = run_feature_ablation(
            X, y_binary, binary_results[best_binary_name]["spec"],
            n_splits, inner_splits, seed, low_upper, medium_upper,
            flag_threshold=flag_threshold, n_repeats=n_repeats,
        )
    else:
        feature_ablation = {"status": "disabled"}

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
        artifact_metadata={
            "status": "primary",
            "positive_class": "cin_general",
            "risk_tier_thresholds": metadata["risk_tiers"]["thresholds"],
            "flag_threshold": flag_threshold,
        },
    )
    multiclass_artifact, multiclass_final = _finalize_model(
        multiclass_results[best_multiclass_name]["spec"],
        X, y_multiclass, inner_splits, seed, "multiclass",
        output_dir / "best_3class_model.joblib",
        artifact_metadata={
            "status": "experimental_secondary",
            "classes": SEVERITY_CLASSES,
        },
    )

    explainability = build_explainability(
        X,
        y_binary,
        binary_artifact,
        importance_repeats=importance_repeats,
        seed=seed,
    )
    permutation_importance_payload = (
        explainability["permutation_importance"]
        if explainability is not None else None
    )

    metrics_payload = {
        "feature_set_version": metadata["feature_set_version"],
        "feature_policy": metadata.get("feature_policy"),
        "modeling_reference": MODELING_REFERENCE,
        "feature_columns": list(X.columns),
        "rows": int(len(X)),
        "target": metadata["target"],
        "risk_tiers": metadata["risk_tiers"],
        "preprocessing": metadata.get("preprocessing"),
        "evaluation": {
            "n_splits": n_splits,
            "n_repeats": n_repeats,
            "inner_splits": inner_splits,
            "bootstrap": bootstrap,
            "importance_repeats": importance_repeats,
            "seed": seed,
            "binary_scoring": "average_precision",
            "multiclass_scoring": "f1_macro",
            "nested_cv": True,
            "flag_threshold": flag_threshold,
            "threshold_grid": THRESHOLD_GRID,
            "max_calibration_ece": MAX_CALIBRATION_ECE,
            "temporal_cutoff_year": metadata.get(
                "temporal_validation", {}
            ).get("cutoff_year"),
            "feature_ablation_enabled": bool(enable_feature_ablation),
        },
        "explainability": explainability,
        "binary_models": {
            name: result["summary"]
            for name, result in binary_results.items()
        },
        "binary_best_model": {
            "name": best_binary_name,
            "status": "primary",
            "final": binary_final,
            "bootstrap_ci": best_binary_ci,
            "tier_analysis_repeat0": best_tiers,
            "threshold_analysis_repeat0": best_thresholds,
            "temporal_validation": (
                temporal_validation.get("selected_model")
                if temporal_validation.get("status") != "skipped"
                else None
            ),
            "permutation_importance": permutation_importance_payload,
            "artifact": (
                (output_dir / "best_binary_model.joblib").name
                if binary_artifact is not None else None
            ),
        },
        "temporal_validation": temporal_validation,
        "feature_ablation": feature_ablation,
        "multiclass_models": {
            name: result["summary"]
            for name, result in multiclass_results.items()
        },
        "multiclass_best_model": {
            "name": best_multiclass_name,
            "status": "experimental_secondary",
            "note": (
                "Severe CIN class is sparse; treat severity output as "
                "experimental and not as the primary screening decision"
            ),
            "final": multiclass_final,
            "classes": SEVERITY_CLASSES,
            "confusion_matrix_repeat0": confusion.tolist(),
            "artifact": (
                (output_dir / "best_3class_model.joblib").name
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
    temporal = best.get("temporal_validation")
    if temporal:
        temporal_metrics = temporal["metrics"]
        t = payload["temporal_validation"]
        print(
            f"  temporal validation ({t['cutoff_year']} cutoff: "
            f"{t['train_rows']} train / {t['test_rows']} test):"
        )
        print(
            f"    PR-AUC {temporal_metrics['pr_auc']:.4f} "
            f"| ROC-AUC {temporal_metrics['roc_auc']:.4f} "
            f"| Brier {temporal_metrics['brier']:.4f} "
            f"| ECE {temporal_metrics['ece']:.4f}"
        )
        for row in temporal["tier_analysis"]:
            print(
                f"    {row['tier']}: n={row['count']} "
                f"observed CIN={row['observed_cin_rate']:.1%}, "
                f"mean predicted={row['mean_predicted_risk']:.1%}"
            )
    print("  threshold analysis (repeat 0 OOF):")
    for row in best["threshold_analysis_repeat0"]:
        print(
            f"    >= {row['threshold']:.2f}: flagged={row['flagged_count']} "
            f"({row['flag_rate']:.1%}), sensitivity={row['sensitivity']:.1%}, "
            f"specificity={row['specificity']:.1%}, "
            f"precision={row['precision']:.1%}, Youden J={row['youden_j']:.3f}"
        )
    importance = best.get("permutation_importance")
    if importance:
        print("  top permutation importance features (ROC-AUC drop):")
        for row in importance["features"][:10]:
            print(
                f"    {row['feature']}: "
                f"{row['importance_mean']:.4f} +/- {row['importance_std']:.4f}"
            )
    ablation = payload.get("feature_ablation", {})
    if ablation.get("status") == "completed":
        print("  feature ablation (nested repeated CV):")
        baseline = ablation["baseline"]["summary"]["pr_auc"]["mean"]
        baseline_ece = ablation["baseline"]["summary"]["ece"]["mean"]
        print(
            f"    baseline ({ablation['baseline']['feature_count']} features): "
            f"PR-AUC {baseline:.4f}, ECE {baseline_ece:.4f}"
        )
        for name, variant in ablation["variants"].items():
            print(
                f"    {name} ({variant['feature_count']} features): "
                f"PR-AUC {variant['summary']['pr_auc']['mean']:.4f} "
                f"(delta {variant['delta_pr_auc']:+.4f}), "
                f"ECE {variant['summary']['ece']['mean']:.4f} "
                f"(delta {variant['delta_ece']:+.4f}), "
                f"cv_favorable={variant['cv_favorable']}"
            )
    elif ablation.get("status") != "completed":
        print(f"  feature ablation: {ablation.get('status')} "
              f"({ablation.get('reason', '')})")
    print()
    print("3-class model comparison (experimental secondary; macro F1 mean +/- std):")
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
    parser.add_argument(
        "--importance-repeats", type=int, default=DEFAULT_IMPORTANCE_REPEATS
    )
    parser.add_argument(
        "--flag-threshold", type=float, default=DEFAULT_FLAG_THRESHOLD
    )
    parser.add_argument(
        "--disable-feature-ablation", action="store_true"
    )
    args = parser.parse_args()

    payload = run_modeling(
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        inner_splits=args.inner_splits,
        bootstrap=args.bootstrap,
        seed=args.seed,
        importance_repeats=args.importance_repeats,
        flag_threshold=args.flag_threshold,
        enable_feature_ablation=not args.disable_feature_ablation,
    )
    _print_summary(payload)


if __name__ == "__main__":
    main()
