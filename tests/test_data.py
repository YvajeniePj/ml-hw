"""Tests for dataset download validation and preparation pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.get_data import EXPECTED_COLUMNS, validate_dataset
from src.prepare import load_prepare_params, prepare_data


def _make_sample_wine_df(n_rows: int, quality_start: int = 4) -> pd.DataFrame:
    rows = []
    for idx in range(n_rows):
        row = {
            col: round(0.1 * idx + i * 0.5, 3)
            for i, col in enumerate(EXPECTED_COLUMNS[:-1])
        }
        row["quality"] = quality_start + (idx % 4)
        rows.append(row)
    return pd.DataFrame(rows)


def test_validate_dataset_passes_valid_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "winequality-red.csv"
    df = _make_sample_wine_df(120)
    df.to_csv(csv_path, sep=";", index=False)

    loaded = validate_dataset(csv_path)
    assert loaded.shape == (120, 12)
    assert list(loaded.columns) == EXPECTED_COLUMNS


def test_validate_dataset_raises_on_missing_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "invalid.csv"
    df = _make_sample_wine_df(120).drop(columns=["quality"])
    df.to_csv(csv_path, sep=";", index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(csv_path)


def test_prepare_data_deduplicates_and_splits(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    raw_dir.mkdir(parents=True)

    red_unique = _make_sample_wine_df(100, quality_start=4)
    red_with_dups = pd.concat([red_unique, red_unique.iloc[:10]], ignore_index=True)
    red_with_dups.to_csv(raw_dir / "winequality-red.csv", sep=";", index=False)

    white_df = _make_sample_wine_df(100, quality_start=5)
    white_df["alcohol"] = white_df["alcohol"] + 1.5
    white_df.to_csv(raw_dir / "winequality-white.csv", sep=";", index=False)

    summary = prepare_data(
        raw_dir=raw_dir,
        output_dir=prepared_dir,
        test_size=0.2,
        random_state=42,
        drop_duplicates=True,
    )

    assert summary["raw_rows"] == 210
    assert summary["duplicates_removed"] == 10
    assert summary["prepared_rows"] == 200
    assert summary["train_rows"] == 160
    assert summary["test_rows"] == 40
    assert summary["red_wine_rows"] == 100
    assert summary["white_wine_rows"] == 100

    train_df = pd.read_csv(prepared_dir / "train.csv")
    test_df = pd.read_csv(prepared_dir / "test.csv")
    assert "fixed_acidity" in train_df.columns
    assert "is_red" in train_df.columns
    assert set(train_df["is_red"].unique()) == {0, 1}
    assert len(train_df) + len(test_df) == 200


def test_load_prepare_params_rejects_invalid_test_size(tmp_path: Path) -> None:
    params_path = tmp_path / "params.yaml"
    params_path.write_text("prepare:\n  test_size: 1.5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="test_size"):
        load_prepare_params(params_path)
