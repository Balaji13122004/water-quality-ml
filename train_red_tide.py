from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET = "target_bloom_next_7d"
DATE_COLUMN = "date"
SPLITS = {
    "train": "early_warning_train.csv",
    "validation": "early_warning_validation.csv",
    "test": "early_warning_test.csv",
}


def load_split(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    return pd.read_csv(path)


def audit_splits(splits: dict[str, pd.DataFrame]) -> None:
    for name, frame in splits.items():
        print(f"\n{name.title()} columns ({len(frame.columns)}):")
        print(", ".join(frame.columns))
        print(f"{name.title()} target counts:")
        print(frame[TARGET].value_counts(dropna=False).sort_index().to_string())
        if "current_is_bloom" in frame.columns:
            print(f"{name.title()} current_is_bloom counts:")
            print(
                frame["current_is_bloom"]
                .value_counts(dropna=False)
                .sort_index()
                .to_string()
            )
        missing = frame.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        print(f"{name.title()} missing values:")
        if missing.empty:
            print("None")
        else:
            print(missing.to_string())


def validate_splits(splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    required = {TARGET, DATE_COLUMN}
    for name, frame in splits.items():
        missing_columns = required - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{name} split is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
        if frame[DATE_COLUMN].isna().any():
            raise ValueError(f"{name} split contains invalid or missing dates.")
        if frame[TARGET].isna().any():
            raise ValueError(f"{name} split contains missing target labels.")
        values = set(frame[TARGET].unique())
        if not values.issubset({0, 1}):
            raise ValueError(
                f"{name} target must contain only 0 and 1; found {sorted(values)}"
            )
        frame[TARGET] = frame[TARGET].astype(int)

    if not (
        splits["train"][DATE_COLUMN].max()
        < splits["validation"][DATE_COLUMN].min()
        and splits["validation"][DATE_COLUMN].max()
        < splits["test"][DATE_COLUMN].min()
    ):
        raise ValueError("Train, validation, and test date ranges must not overlap.")

    return splits


def read_features(path: Path, columns: set[str]) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Feature allowlist not found: {path}")
    features = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not features:
        raise ValueError("Feature allowlist is empty.")
    if len(features) != len(set(features)):
        raise ValueError("Feature allowlist contains duplicate column names.")

    missing = set(features) - columns
    if missing:
        raise ValueError(
            "Feature allowlist references missing columns: "
            + ", ".join(sorted(missing))
        )
    forbidden = [
        feature
        for feature in features
        if feature.startswith("target_")
        or feature in {TARGET, "days_to_next_observation", DATE_COLUMN, "split"}
    ]
    if forbidden:
        raise ValueError(
            "Feature allowlist contains target or non-prediction-time columns: "
            + ", ".join(forbidden)
        )
    return features


def build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Histogram Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        learning_rate=0.08,
                        max_iter=150,
                        max_leaf_nodes=31,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def metrics_for(y_true: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
    }


def choose_threshold(
    probabilities: np.ndarray, y_true: pd.Series
) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_metrics: dict[str, float] | None = None
    for threshold in np.linspace(0.01, 0.99, 99):
        predicted = (probabilities >= threshold).astype(int)
        current_metrics = metrics_for(y_true, predicted)
        if best_metrics is None or (
            current_metrics["f1"],
            current_metrics["recall"],
            current_metrics["precision"],
            threshold,
        ) > (
            best_metrics["f1"],
            best_metrics["recall"],
            best_metrics["precision"],
            best_threshold,
        ):
            best_threshold = float(threshold)
            best_metrics = current_metrics

    if best_metrics is None:
        raise RuntimeError("Could not select a threshold from validation results.")
    return best_threshold, best_metrics


def baseline_predictions(frame: pd.DataFrame, baseline_name: str) -> np.ndarray:
    if baseline_name == "Regional 30-day history (>0)":
        column = "regional_30d_bloom_days"
        if column not in frame.columns:
            raise ValueError(f"Dataset is missing baseline column: {column}")
        values = pd.to_numeric(frame[column], errors="coerce")
    else:
        column = "current_is_bloom"
        if column not in frame.columns:
            raise ValueError(f"Dataset is missing baseline column: {column}")
        values = pd.to_numeric(frame[column], errors="coerce")

    if values.isna().any():
        raise ValueError(f"Baseline column {column} contains missing or invalid values.")
    if baseline_name == "Regional 30-day history (>0)":
        return (values > 0).astype(int).to_numpy()
    if not set(values.unique()).issubset({0, 1}):
        raise ValueError("current_is_bloom baseline must contain only 0/1 values.")
    return values.astype(int).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a time-aware Florida red-tide classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/red_tide"),
        help="Folder containing the downloaded train, validation, and test CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/red_tide"),
        help="Folder for the audit, metrics, confusion matrix, and selected model.",
    )
    args = parser.parse_args()

    splits = {
        name: load_split(args.data_dir / filename)
        for name, filename in SPLITS.items()
    }
    all_columns = set(splits["train"].columns)
    if any(set(frame.columns) != all_columns for frame in splits.values()):
        raise ValueError("Train, validation, and test CSVs have different columns.")

    audit_splits(splits)
    splits = validate_splits(splits)
    features = read_features(args.data_dir / "feature_columns.txt", all_columns)

    for name, frame in splits.items():
        for column in features:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        print(
            f"{name.title()} dates: {frame[DATE_COLUMN].min().date()} "
            f"to {frame[DATE_COLUMN].max().date()}"
        )

    x_train = splits["train"][features]
    y_train = splits["train"][TARGET]
    x_validation = splits["validation"][features]
    y_validation = splits["validation"][TARGET]
    x_test = splits["test"][features]
    y_test = splits["test"][TARGET]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    audit_rows = []
    class_rows = []
    for name, frame in splits.items():
        for column in frame.columns:
            audit_rows.append(
                {
                    "split": name,
                    "column": column,
                    "missing_count": int(frame[column].isna().sum()),
                    "missing_fraction": float(frame[column].isna().mean()),
                }
            )
        counts = frame[TARGET].value_counts().sort_index()
        class_rows.extend(
            {"split": name, "class": label, "count": int(count)}
            for label, count in counts.items()
        )
    pd.DataFrame(audit_rows).to_csv(args.output_dir / "data_audit.csv", index=False)
    pd.DataFrame(class_rows).to_csv(
        args.output_dir / "class_counts.csv", index=False
    )

    selection_rows: list[dict[str, float | str]] = []
    candidates: list[tuple[str, Pipeline, float, dict[str, float]]] = []
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_validation)[:, 1]
        best_threshold, best_metrics = choose_threshold(
            probabilities, y_validation
        )
        selection_rows.append(
            {
                "model": name,
                "validation_threshold": best_threshold,
                **{
                    f"validation_{metric}": score
                    for metric, score in best_metrics.items()
                },
            }
        )
        candidates.append((name, model, best_threshold, best_metrics))

    selection = pd.DataFrame(selection_rows).sort_values(
        ["validation_f1", "validation_recall", "validation_precision"],
        ascending=False,
    )
    selection.to_csv(args.output_dir / "validation_model_selection.csv", index=False)
    selected_name = str(selection.iloc[0]["model"])
    _, selected_model, full_threshold, full_metrics = next(
        candidate for candidate in candidates if candidate[0] == selected_name
    )

    no_wind_features = [
        feature
        for feature in features
        if feature
        not in {"wind_speed_mph", "wind_direction_deg", "wind_speed_missing"}
    ]
    no_wind_model = build_models()[selected_name]
    no_wind_model.fit(x_train[no_wind_features], y_train)
    no_wind_probabilities = no_wind_model.predict_proba(
        x_validation[no_wind_features]
    )[:, 1]
    no_wind_threshold, no_wind_metrics = choose_threshold(
        no_wind_probabilities, y_validation
    )

    current_is_always_zero = all(
        (splits[name]["current_is_bloom"] == 0).all()
        for name in ("train", "validation")
    )
    if current_is_always_zero:
        baseline_name = "Regional 30-day history (>0)"
        print(
            "\ncurrent_is_bloom is always 0 in train and validation; "
            "using regional_30d_bloom_days > 0 as the baseline."
        )
    else:
        baseline_name = "Current-bloom rule"

    validation_baseline_predictions = baseline_predictions(
        splits["validation"], baseline_name
    )
    baseline_validation_metrics = metrics_for(
        y_validation, validation_baseline_predictions
    )

    comparison_rows = [
        {
            "model": baseline_name,
            "threshold": np.nan,
            **baseline_validation_metrics,
        },
        {
            "model": selected_name,
            "threshold": full_threshold,
            **full_metrics,
        },
        {
            "model": f"{selected_name} (without wind)",
            "threshold": no_wind_threshold,
            **no_wind_metrics,
        },
    ]
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(args.output_dir / "validation_comparison.csv", index=False)
    print("\nValidation-only comparison (precision, recall, and F1):")
    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
            na_rep="rule",
        )
    )

    variants = [
        (selected_name, selected_name, features, full_threshold, full_metrics),
        (
            f"{selected_name} (without wind)",
            selected_name,
            no_wind_features,
            no_wind_threshold,
            no_wind_metrics,
        ),
    ]
    selected_variant, _, selected_features, threshold, _ = max(
        variants,
        key=lambda variant: (
            variant[4]["f1"],
            variant[4]["recall"],
            variant[4]["precision"],
        ),
    )

    final_model = build_models()[selected_name]
    x_train_validation = pd.concat([x_train, x_validation], axis=0)
    y_train_validation = pd.concat([y_train, y_validation], axis=0)
    final_model.fit(x_train_validation[selected_features], y_train_validation)
    test_probabilities = final_model.predict_proba(
        x_test[selected_features]
    )[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    positive_metrics = metrics_for(y_test, test_predictions)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    test_baseline_predictions = baseline_predictions(splits["test"], baseline_name)
    baseline_metrics = metrics_for(y_test, test_baseline_predictions)
    baseline_matrix = confusion_matrix(
        y_test, test_baseline_predictions, labels=[0, 1]
    )

    test_results = pd.DataFrame(
        [
            {"model": baseline_name, **baseline_metrics},
            {"model": selected_variant, **positive_metrics},
        ]
    )
    test_results.to_csv(args.output_dir / "test_metrics.csv", index=False)
    matrix_labels = ["actual_no_bloom", "actual_bloom"]
    prediction_labels = ["predicted_no_bloom", "predicted_bloom"]
    pd.DataFrame(matrix, index=matrix_labels, columns=prediction_labels).to_csv(
        args.output_dir / "confusion_matrix.csv"
    )
    pd.DataFrame(
        baseline_matrix,
        index=matrix_labels,
        columns=prediction_labels,
    ).to_csv(args.output_dir / "baseline_confusion_matrix.csv")

    predictions = splits["test"][[DATE_COLUMN, TARGET]].copy()
    predictions["predicted_bloom_probability"] = test_probabilities
    predictions["predicted_bloom"] = test_predictions
    predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)
    joblib.dump(
        {
            "model": final_model,
            "features": selected_features,
            "target": TARGET,
            "date_column": DATE_COLUMN,
            "threshold": threshold,
            "model_name": selected_variant,
        },
        args.output_dir / "best_model.joblib",
    )

    print("\nValidation model selection:")
    print(selection.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSelected model: {selected_variant}")
    print(f"Threshold chosen on validation: {threshold:.2f}")
    print("\nTest metrics:")
    print(test_results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nSelected model test confusion matrix (actual rows, predicted columns):")
    print(pd.DataFrame(matrix, index=matrix_labels, columns=prediction_labels))
    print(f"\n{baseline_name} test confusion matrix:")
    print(
        pd.DataFrame(
            baseline_matrix,
            index=matrix_labels,
            columns=prediction_labels,
        )
    )
    print(f"\nArtifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
