from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


FEATURES = [
    "Temperature (°C)",
    "Dissolved Oxygen (mg/L)",
    "pH",
    "Turbidity (NTU)",
]
TARGET = "Health Status"
TIMESTAMP = "Datetime"


def find_dataset(data_path: Path | None) -> Path:
    if data_path is not None:
        if not data_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {data_path}")
        return data_path

    candidates = sorted(Path("data/raw").rglob("*.xlsx"))
    if not candidates:
        raise FileNotFoundError(
            "No .xlsx dataset found under data/raw. Download the Kaggle dataset "
            "and pass its path with --data."
        )
    if len(candidates) > 1:
        paths = "\n".join(str(path) for path in candidates)
        raise ValueError(f"More than one .xlsx file found under data/raw:\n{paths}")
    return candidates[0]


def build_models() -> dict[str, Pipeline]:
    return {
        "SVM": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", SVC()),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    GradientBoostingClassifier(random_state=42),
                ),
            ]
        ),
        "KNN": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare classifiers for aquaculture water-quality monitoring."
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Path to the Kaggle Excel workbook (defaults to the only .xlsx in data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory for metrics, analysis, predictions, and the selected model.",
    )
    args = parser.parse_args()

    dataset_path = find_dataset(args.data)
    data = pd.read_excel(dataset_path)
    required = FEATURES + [TARGET, TIMESTAMP]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing)}"
        )

    data = data[required].copy()
    data[TIMESTAMP] = pd.to_datetime(data[TIMESTAMP], errors="coerce")
    data = data.dropna(subset=[TARGET, TIMESTAMP]).sort_values(TIMESTAMP)
    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.reset_index(drop=True)

    if len(data) < 10:
        raise ValueError("At least 10 valid observations are required.")

    split_index = int(len(data) * 0.8)
    train_data = data.iloc[:split_index]
    test_data = data.iloc[split_index:]
    if train_data[TARGET].nunique() < 2:
        raise ValueError(
            "The chronological training period contains fewer than two target "
            "classes; the classifiers cannot be trained."
        )

    x_train = train_data[FEATURES]
    y_train = train_data[TARGET]
    x_test = test_data[FEATURES]
    y_test = test_data[TARGET]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    x_train.describe().to_csv(args.output_dir / "feature_summary.csv")
    x_train.corr().to_csv(args.output_dir / "feature_correlations.csv")

    results: list[dict[str, float | str]] = []
    fitted_models: dict[str, Pipeline] = {}
    predictions: dict[str, pd.Series] = {}
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        fitted_models[name] = model
        predictions[name] = pd.Series(predicted, index=test_data.index)
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predicted),
                "precision_macro": precision_score(
                    y_test, predicted, average="macro", zero_division=0
                ),
                "recall_macro": recall_score(
                    y_test, predicted, average="macro", zero_division=0
                ),
                "f1_macro": f1_score(
                    y_test, predicted, average="macro", zero_division=0
                ),
            }
        )

    metrics = pd.DataFrame(results).sort_values(
        ["f1_macro", "accuracy"], ascending=False
    )
    metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)
    best_name = str(metrics.iloc[0]["model"])
    joblib.dump(
        {
            "model": fitted_models[best_name],
            "features": FEATURES,
            "target": TARGET,
            "model_name": best_name,
        },
        args.output_dir / "best_model.joblib",
    )

    holdout = test_data[[TIMESTAMP, TARGET]].rename(columns={TARGET: "actual"})
    holdout["predicted"] = predictions[best_name]
    holdout.to_csv(args.output_dir / "holdout_predictions.csv", index=False)

    print(f"Dataset: {dataset_path}")
    print(f"Rows: {len(data)} ({len(train_data)} train, {len(test_data)} holdout)")
    print(f"Target classes: {', '.join(map(str, sorted(data[TARGET].unique())))}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Selected model: {best_name}")
    print(f"Results saved in: {args.output_dir}")


if __name__ == "__main__":
    main()
