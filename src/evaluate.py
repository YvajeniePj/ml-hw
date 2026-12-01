"""Evaluate trained model on prepared test set and save metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_test_data(test_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load prepared test dataset and validate schema."""
    if not test_path.exists():
        raise FileNotFoundError(
            f"Prepared test data not found at {test_path}. "
            "Run 'uv run dvc repro prepare' first."
        )

    df = pd.read_csv(test_path)
    if df.empty:
        raise ValueError(f"Test dataset at {test_path} is empty.")

    target_col = "quality"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {test_path}.")

    x_test = df.drop(columns=[target_col])
    y_test = df[target_col]
    return x_test, y_test


def evaluate_model(
    model_path: Path,
    test_path: Path,
) -> dict[str, float]:
    """Load model, run inference on test data, and compute metrics."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Run 'uv run dvc repro train' first."
        )

    model = joblib.load(model_path)
    x_test, y_test = load_test_data(test_path)

    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None and list(expected_features) != list(
        x_test.columns
    ):
        raise ValueError(
            "Feature mismatch between trained model and test dataset: "
            f"expected {list(expected_features)}, got {list(x_test.columns)}"
        )

    y_pred = model.predict(x_test)
    if not np.all(np.isfinite(y_pred)):
        raise ValueError("Model predictions contain NaN or infinite values.")

    mse = mean_squared_error(y_test, y_pred)
    metrics = {
        "mse": round(float(mse), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
    }
    return metrics


def save_metrics(metrics: dict[str, float], metrics_path: Path) -> None:
    """Save evaluation metrics to JSON."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Metrics saved to {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained model on prepared Wine Quality test set."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/model.pkl"),
        help="Path to trained model artifact",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("data/prepared/test.csv"),
        help="Path to prepared test CSV",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=Path("artifacts/metrics.json"),
        help="Output path for metrics JSON",
    )
    args = parser.parse_args()

    try:
        metrics = evaluate_model(args.model_path, args.test_path)
        print("Evaluation Results on Test Set:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name.upper()}: {value}")
        save_metrics(metrics, args.metrics_path)
        print("Evaluation stage completed successfully!")
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"[ERROR] Stage 'evaluate' failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
