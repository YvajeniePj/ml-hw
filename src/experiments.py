"""Run and track MLflow experiments on the prepared Wine Quality dataset."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_git_commit() -> str:
    """Return current Git commit hash or 'unknown' if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def get_data_version_info(
    params_path: Path = Path("params.yaml"),
    lock_path: Path = Path("dvc.lock"),
) -> tuple[str, str]:
    """Resolve current dataset version tag and DVC prepared data md5 hash."""
    data_version = "data-v1"
    if params_path.exists():
        with open(params_path, encoding="utf-8") as f:
            params = yaml.safe_load(f) or {}
        if params.get("data", {}).get("include_white", False):
            data_version = "data-v2"

    data_md5 = "unknown"
    if lock_path.exists():
        with open(lock_path, encoding="utf-8") as f:
            lock_data = yaml.safe_load(f) or {}
        prepare_outs = lock_data.get("stages", {}).get("prepare", {}).get("outs", [])
        for out in prepare_outs:
            if out.get("path") == "data/prepared":
                data_md5 = str(out.get("md5", "unknown"))
                break

    return data_version, data_md5


def load_prepared_splits(
    prepared_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load prepared train and test splits."""
    train_path = prepared_dir / "train.csv"
    test_path = prepared_dir / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset splits not found in {prepared_dir}. "
            "Run 'uv run dvc repro' or 'uv run dvc pull' first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target_col = "quality"
    x_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    x_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    return x_train, x_test, y_train, y_test


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": round(float(mse), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def build_experiment_configs(random_state: int = 42) -> list[dict]:
    """Define baseline and two meaningful model iterations."""
    return [
        {
            "run_name": "baseline_ridge",
            "role": "baseline",
            "description": "Linear Ridge regression with StandardScaler",
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=1.0, random_state=random_state)),
                ]
            ),
            "params": {
                "model_family": "Ridge",
                "scaling": "StandardScaler",
                "alpha": 1.0,
                "n_estimators": 0,
                "max_depth": 0,
                "learning_rate": 0.0,
                "random_state": random_state,
            },
        },
        {
            "run_name": "exp1_random_forest",
            "role": "change_1_ensemble_trees",
            "description": "RandomForestRegressor with tuned depth and features",
            "estimator": RandomForestRegressor(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "model_family": "RandomForestRegressor",
                "scaling": "none",
                "alpha": 0.0,
                "n_estimators": 200,
                "max_depth": 16,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "learning_rate": 0.0,
                "random_state": random_state,
            },
        },
        {
            "run_name": "exp2_hist_gradient_boosting",
            "role": "change_2_gradient_boosting",
            "description": "HistGradientBoostingRegressor with L2 regularization",
            "estimator": HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_depth=8,
                l2_regularization=1.0,
                min_samples_leaf=20,
                random_state=random_state,
            ),
            "params": {
                "model_family": "HistGradientBoostingRegressor",
                "scaling": "none",
                "alpha": 0.0,
                "n_estimators": 300,
                "max_depth": 8,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "learning_rate": 0.05,
                "random_state": random_state,
            },
        },
    ]


def run_experiments(
    prepared_dir: Path = Path("data/prepared"),
    experiment_name: str = "wine-quality-experiments",
    tracking_uri: str | None = None,
    results_path: Path = Path("artifacts/experiments_results.json"),
) -> list[dict]:
    """Run all experiment runs and log parameters, metrics, tags, and models."""
    resolved_uri = tracking_uri or os.environ.get(
        "MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"
    )
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)

    x_train, x_test, y_train, y_test = load_prepared_splits(prepared_dir)
    git_commit = get_git_commit()
    data_version, data_md5 = get_data_version_info()

    configs = build_experiment_configs(random_state=42)
    results: list[dict] = []
    input_example = x_train.iloc[:5].astype("float64")

    print(f"MLflow Tracking URI: {resolved_uri}")
    print(f"Experiment: {experiment_name}")
    print(f"Data version: {data_version} (md5={data_md5})")
    print(f"Git commit: {git_commit}")
    print(f"Train rows: {len(x_train)}, Test rows: {len(x_test)}\n")

    for cfg in configs:
        run_name = cfg["run_name"]
        model = cfg["estimator"]
        model.fit(x_train, y_train)

        train_metrics = compute_metrics(y_train, model.predict(x_train))
        test_metrics = compute_metrics(y_test, model.predict(x_test))

        run_params = {
            **cfg["params"],
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "n_features": x_train.shape[1],
        }
        run_metrics = {
            "rmse": test_metrics["rmse"],
            "mae": test_metrics["mae"],
            "r2": test_metrics["r2"],
            "mse": test_metrics["mse"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
        }

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {
                    "data_version": data_version,
                    "data_md5": data_md5,
                    "git_commit": git_commit,
                    "mlflow.source.git.commit": git_commit,
                    "run_role": cfg["role"],
                    "dataset": "wine-quality-prepared",
                    "description": cfg["description"],
                }
            )
            mlflow.log_params(run_params)
            mlflow.log_metrics(run_metrics)
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=input_example,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            with tempfile.TemporaryDirectory() as tmp_dir:
                local_model_dir = Path(tmp_dir) / "model"
                mlflow.sklearn.save_model(
                    sk_model=model,
                    path=str(local_model_dir),
                    input_example=input_example,
                    serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                )
                mlflow.log_artifacts(str(local_model_dir), artifact_path="model")

            run_record = {
                "run_id": run.info.run_id,
                "run_name": run_name,
                "role": cfg["role"],
                "model_family": cfg["params"]["model_family"],
                "data_version": data_version,
                "git_commit": git_commit[:7],
                **run_metrics,
            }
            results.append(run_record)
            print(
                f"[{run_name}] RMSE={test_metrics['rmse']:.4f}, "
                f"MAE={test_metrics['mae']:.4f}, R2={test_metrics['r2']:.4f} "
                f"(train_RMSE={train_metrics['rmse']:.4f}, run_id={run.info.run_id})"
            )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"\nSaved experiment summary to {results_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run baseline and model comparison experiments in MLflow."
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path("data/prepared"),
        help="Directory with prepared train.csv and test.csv splits",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="wine-quality-experiments",
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Optional MLflow tracking URI",
    )
    args = parser.parse_args()

    run_experiments(
        prepared_dir=args.prepared_dir,
        experiment_name=args.experiment_name,
        tracking_uri=args.tracking_uri,
    )


if __name__ == "__main__":
    main()
