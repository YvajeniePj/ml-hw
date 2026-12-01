"""Prepare and split raw Wine Quality datasets into clean train/test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_prepare_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load and validate prepare parameters from params.yaml."""
    defaults = {
        "test_size": 0.2,
        "random_state": 42,
        "drop_duplicates": True,
    }
    if not params_path.exists():
        return defaults
    with open(params_path, encoding="utf-8") as f:
        params = yaml.safe_load(f) or {}
    prep = params.get("prepare", {})
    test_size = float(prep.get("test_size", defaults["test_size"]))
    if not 0.0 < test_size < 1.0:
        raise ValueError(
            f"Invalid prepare.test_size={test_size}: must be strictly between 0 and 1."
        )
    return {
        "test_size": test_size,
        "random_state": int(prep.get("random_state", defaults["random_state"])),
        "drop_duplicates": bool(
            prep.get("drop_duplicates", defaults["drop_duplicates"])
        ),
    }


def load_raw_datasets(raw_dir: Path) -> pd.DataFrame:
    """Load available raw wine datasets and add wine type indicator."""
    red_path = raw_dir / "winequality-red.csv"
    white_path = raw_dir / "winequality-white.csv"

    if not red_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {red_path}. Run get_data first."
        )

    frames: list[pd.DataFrame] = []

    red_df = pd.read_csv(red_path, sep=";")
    red_df["is_red"] = 1
    frames.append(red_df)
    print(f"Loaded red wine dataset: {len(red_df)} rows")

    if white_path.exists():
        white_df = pd.read_csv(white_path, sep=";")
        white_df["is_red"] = 0
        frames.append(white_df)
        print(f"Loaded white wine dataset: {len(white_df)} rows")

    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        raise ValueError("Combined raw dataset is empty.")
    return combined


def prepare_data(
    raw_dir: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
    drop_duplicates: bool = True,
) -> dict:
    """Clean raw data, split into train/test, and save prepared files."""
    df = load_raw_datasets(raw_dir)
    raw_rows = len(df)

    df.columns = [col.strip().replace(" ", "_") for col in df.columns]

    df = df.dropna().reset_index(drop=True)

    duplicates_removed = 0
    if drop_duplicates:
        before_dedup = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before_dedup - len(df)
        print(f"Removed {duplicates_removed} duplicate rows (remaining: {len(df)})")

    if "quality" not in df.columns:
        raise ValueError("Target column 'quality' is missing after preprocessing.")

    stratify_col = df["quality"] if df["quality"].value_counts().min() >= 2 else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "dataset.csv"
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    summary_path = output_dir / "summary.json"

    df.to_csv(dataset_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    summary = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "prepared_rows": len(df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "num_features": len(df.columns) - 1,
        "red_wine_rows": int((df["is_red"] == 1).sum()),
        "white_wine_rows": int((df["is_red"] == 0).sum()),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(
        f"Saved prepared datasets to {output_dir}: "
        f"dataset={len(df)}, train={len(train_df)}, test={len(test_df)}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Wine Quality dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory with raw datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/prepared"),
        help="Directory to save prepared datasets",
    )
    args = parser.parse_args()

    try:
        params = load_prepare_params()
        prepare_data(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            test_size=params["test_size"],
            random_state=params["random_state"],
            drop_duplicates=params["drop_duplicates"],
        )
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"[ERROR] Stage 'prepare' failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
