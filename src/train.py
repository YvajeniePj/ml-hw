"""Train RandomForestRegressor on prepared dataset using YAML parameters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor


def load_train_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load and validate training hyperparameters from params.yaml."""
    defaults = {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "random_state": 42,
    }
    if not params_path.exists():
        return defaults

    with open(params_path, encoding="utf-8") as f:
        params = yaml.safe_load(f) or {}

    train_cfg = params.get("train", {})
    n_estimators = int(train_cfg.get("n_estimators", defaults["n_estimators"]))
    raw_max_depth = train_cfg.get("max_depth", defaults["max_depth"])
    max_depth = int(raw_max_depth) if raw_max_depth is not None else None
    min_samples_leaf = int(
        train_cfg.get("min_samples_leaf", defaults["min_samples_leaf"])
    )
    max_features = train_cfg.get("max_features", defaults["max_features"])
    random_state = int(train_cfg.get("random_state", defaults["random_state"]))

    if n_estimators < 1:
        raise ValueError(f"Invalid train.n_estimators={n_estimators}: must be >= 1.")
    if max_depth is not None and max_depth < 1:
        raise ValueError(f"Invalid train.max_depth={max_depth}: must be >= 1 or null.")
    if min_samples_leaf < 1:
        raise ValueError(
            f"Invalid train.min_samples_leaf={min_samples_leaf}: must be >= 1."
        )

    return {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
        "random_state": random_state,
    }


def load_train_data(train_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load prepared training dataset and validate schema."""
    if not train_path.exists():
        raise FileNotFoundError(
            f"Prepared training data not found at {train_path}. "
            "Run 'uv run dvc repro prepare' first."
        )

    df = pd.read_csv(train_path)
    if df.empty or len(df) < 10:
        raise ValueError(
            f"Training dataset at {train_path} has too few rows ({len(df)})."
        )

    target_col = "quality"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {train_path}.")

    x_train = df.drop(columns=[target_col])
    y_train = df[target_col]
    return x_train, y_train


def train_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    max_features: str | float | int,
    random_state: int,
) -> RandomForestRegressor:
    """Fit RandomForestRegressor with the specified hyperparameters."""
    print(
        "Training RandomForestRegressor("
        f"n_estimators={n_estimators}, max_depth={max_depth}, "
        f"min_samples_leaf={min_samples_leaf}, max_features={max_features}, "
        f"random_state={random_state})..."
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def save_model(model: RandomForestRegressor, model_path: Path) -> None:
    """Persist trained model artifact."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path} ({model_path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train RandomForestRegressor on prepared Wine Quality dataset."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("data/prepared/train.csv"),
        help="Path to prepared training CSV",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/model.pkl"),
        help="Output path for trained model",
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=Path("params.yaml"),
        help="Path to YAML configuration",
    )
    args = parser.parse_args()

    try:
        params = load_train_params(args.params_path)
        x_train, y_train = load_train_data(args.train_path)
        print(
            f"Loaded {len(x_train)} training samples with {x_train.shape[1]} features."
        )
        model = train_model(
            x_train=x_train,
            y_train=y_train,
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=params["random_state"],
        )
        save_model(model, args.model_path)
        print("Training stage completed successfully!")
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"[ERROR] Stage 'train' failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
