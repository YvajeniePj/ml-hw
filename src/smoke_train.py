"""Run smoke training, log to MLflow/GitLab, and register model version 0.1.0."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.evaluate import evaluate_model, save_metrics
from src.train import load_train_data, load_train_params, save_model, train_model

MODEL_NAME = "wine-quality-rf"
MODEL_VERSION = "0.1.0"
DATASET_DESCRIPTION = (
    "Wine Quality Dataset (UCI Machine Learning Repository ID 186, CC BY 4.0): "
    "prepared dataset v2 combining red and white wines (5,320 deduplicated rows, "
    "12 physicochemical features + is_red, target: quality in [3..9])."
)


def get_git_commit() -> str:
    """Resolve current commit SHA from CI environment or local git."""
    ci_sha = os.environ.get("CI_COMMIT_SHA")
    if ci_sha:
        return ci_sha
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


def register_model_version(
    client: MlflowClient,
    model_dir: Path,
    metrics_path: Path,
    metrics: dict[str, float],
    run_id: str,
) -> None:
    """Register model version 0.1.0 with dataset description, metrics, and artifacts."""
    try:
        client.create_registered_model(
            name=MODEL_NAME,
            description=DATASET_DESCRIPTION,
        )
        print(f"Created registered model '{MODEL_NAME}'.")
    except MlflowException:
        print(f"Registered model '{MODEL_NAME}' already exists.")

    existing_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    target_version = None
    for mv in existing_versions:
        if mv.version == MODEL_VERSION or (
            isinstance(mv.tags, dict) and mv.tags.get("gitlab.version") == MODEL_VERSION
        ):
            target_version = mv
            break

    if target_version is None:
        target_version = client.create_model_version(
            name=MODEL_NAME,
            source=f"runs:/{run_id}/model",
            run_id=run_id,
            description=f"{DATASET_DESCRIPTION} Metrics: {metrics}",
            tags={"gitlab.version": MODEL_VERSION},
        )
        print(f"Registered '{MODEL_NAME}' version {MODEL_VERSION}.")
    else:
        print(
            f"Model '{MODEL_NAME}' version {MODEL_VERSION} already exists "
            f"(internal version={target_version.version})."
        )

    reg_run_id = getattr(target_version, "run_id", None)
    if reg_run_id and reg_run_id != run_id:
        for key, value in metrics.items():
            client.log_metric(reg_run_id, key, value)
        client.log_artifacts(reg_run_id, str(model_dir), artifact_path="model")
        client.log_artifact(reg_run_id, str(metrics_path))


def run_smoke_train(
    train_path: Path,
    test_path: Path,
    params_path: Path,
    model_path: Path,
    metrics_path: Path,
    experiment_name: str,
) -> dict[str, float]:
    """Train model, evaluate, save artifacts, and track in MLflow/GitLab."""
    params = load_train_params(params_path)
    x_train, y_train = load_train_data(train_path)

    model = train_model(
        x_train=x_train,
        y_train=y_train,
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        random_state=params["random_state"],
    )
    save_model(model, model_path)

    metrics = evaluate_model(model_path, test_path)
    save_metrics(metrics, metrics_path)
    print("Smoke train metrics:", metrics)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    print(f"Logging to MLflow tracking URI: {tracking_uri}")

    git_commit = get_git_commit()
    input_example = x_train.iloc[:5].astype("float64")

    with mlflow.start_run(run_name="smoke-train") as run:
        tags = {
            "data_version": "data-v2",
            "git_commit": git_commit,
            "mlflow.source.git.commit": git_commit,
            "dataset": "wine-quality-prepared",
            "dataset_description": DATASET_DESCRIPTION,
        }
        ci_job_id = os.environ.get("CI_JOB_ID")
        if ci_job_id:
            tags["gitlab.CI_JOB_ID"] = ci_job_id
        ci_job_url = os.environ.get("CI_JOB_URL")
        if ci_job_url:
            tags["gitlab.CI_JOB_URL"] = ci_job_url
        ci_pipeline_url = os.environ.get("CI_PIPELINE_URL")
        if ci_pipeline_url:
            tags["gitlab.CI_PIPELINE_URL"] = ci_pipeline_url

        mlflow.set_tags(tags)
        mlflow.log_params(
            {
                **params,
                "train_rows": len(x_train),
                "n_features": x_train.shape[1],
            }
        )
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp_dir:
            local_model_dir = Path(tmp_dir) / "model"
            mlflow.sklearn.save_model(
                sk_model=model,
                path=str(local_model_dir),
                input_example=input_example,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
            mlflow.log_artifacts(str(local_model_dir), artifact_path="model")
            mlflow.log_artifact(str(metrics_path))

            client = MlflowClient()
            register_model_version(
                client=client,
                model_dir=local_model_dir,
                metrics_path=metrics_path,
                metrics=metrics,
                run_id=run.info.run_id,
            )

        print(f"MLflow run completed: {run.info.run_id}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run smoke training and log to MLflow / GitLab Model Registry."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("data/prepared/train.csv"),
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("data/prepared/test.csv"),
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=Path("params.yaml"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/model.pkl"),
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=Path("artifacts/metrics.json"),
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="wine-quality-ci",
    )
    args = parser.parse_args()

    try:
        run_smoke_train(
            train_path=args.train_path,
            test_path=args.test_path,
            params_path=args.params_path,
            model_path=args.model_path,
            metrics_path=args.metrics_path,
            experiment_name=args.experiment_name,
        )
    except (FileNotFoundError, ValueError, KeyError, OSError, MlflowException) as exc:
        print(f"[ERROR] Smoke training failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
