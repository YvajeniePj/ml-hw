"""Tests for model training, parameter validation, and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate_model
from src.train import load_train_data, load_train_params, save_model, train_model


def _create_prepared_splits(
    base_dir: Path, n_train: int = 80, n_test: int = 20
) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    feature_names = [
        "fixed_acidity",
        "volatile_acidity",
        "citric_acid",
        "residual_sugar",
        "chlorides",
        "free_sulfur_dioxide",
        "total_sulfur_dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
        "is_red",
    ]

    def build_df(n_rows: int) -> pd.DataFrame:
        data = {
            name: rng.normal(loc=5.0, scale=1.0, size=n_rows)
            for name in feature_names[:-1]
        }
        data["is_red"] = rng.integers(0, 2, size=n_rows)
        data["quality"] = np.clip(
            np.round(0.4 * data["alcohol"] - 0.3 * data["volatile_acidity"] + 4.0),
            3,
            8,
        ).astype(int)
        return pd.DataFrame(data)

    train_path = base_dir / "train.csv"
    test_path = base_dir / "test.csv"
    build_df(n_train).to_csv(train_path, index=False)
    build_df(n_test).to_csv(test_path, index=False)
    return train_path, test_path


def test_load_train_params_rejects_invalid_values(tmp_path: Path) -> None:
    params_path = tmp_path / "params.yaml"
    params_path.write_text("train:\n  n_estimators: 0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="n_estimators"):
        load_train_params(params_path)


def test_train_and_evaluate_pipeline_produces_valid_metrics(tmp_path: Path) -> None:
    train_path, test_path = _create_prepared_splits(tmp_path)
    model_path = tmp_path / "model.pkl"

    x_train, y_train = load_train_data(train_path)
    model = train_model(
        x_train=x_train,
        y_train=y_train,
        n_estimators=20,
        max_depth=6,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
    )
    save_model(model, model_path)
    assert model_path.exists()
    assert model_path.stat().st_size > 0

    metrics = evaluate_model(model_path, test_path)
    assert set(metrics.keys()) == {"mse", "rmse", "mae", "r2"}
    assert metrics["mse"] >= 0.0
    assert metrics["rmse"] >= 0.0
    assert metrics["mae"] >= 0.0
    assert np.isfinite(metrics["r2"])


def test_evaluate_model_rejects_feature_mismatch(tmp_path: Path) -> None:
    train_path, test_path = _create_prepared_splits(tmp_path)
    model_path = tmp_path / "model.pkl"

    x_train, y_train = load_train_data(train_path)
    model = train_model(
        x_train=x_train,
        y_train=y_train,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42,
    )
    save_model(model, model_path)

    bad_test_df = pd.read_csv(test_path).drop(columns=["alcohol"])
    bad_test_path = tmp_path / "bad_test.csv"
    bad_test_df.to_csv(bad_test_path, index=False)

    with pytest.raises(ValueError, match="Feature mismatch"):
        evaluate_model(model_path, bad_test_path)
