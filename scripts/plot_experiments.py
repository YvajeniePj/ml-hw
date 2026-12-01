"""Generate experiment comparison chart from MLflow results JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    results_path = Path("artifacts/experiments_results.json")
    with open(results_path, encoding="utf-8") as f:
        results = json.load(f)

    labels = [
        "Baseline\n(Ridge)",
        "Exp 1\n(Random Forest)",
        "Exp 2\n(HistGradientBoosting)",
    ]
    rmse_vals = [r["rmse"] for r in results]
    mae_vals = [r["mae"] for r in results]
    test_r2_vals = [r["r2"] for r in results]
    train_r2_vals = [r["train_r2"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    x = np.arange(len(labels))
    width = 0.35

    bars1 = axes[0].bar(
        x - width / 2, rmse_vals, width, label="Test RMSE", color="#3b82f6"
    )
    bars2 = axes[0].bar(
        x + width / 2, mae_vals, width, label="Test MAE", color="#10b981"
    )
    axes[0].set_title("Ошибки на тестовой выборке (меньше — лучше)", fontsize=11)
    axes[0].set_ylabel("Значение ошибки")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0, max(rmse_vals) * 1.22)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()

    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        axes[0].annotate(
            f"{height:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    bars3 = axes[1].bar(
        x - width / 2, train_r2_vals, width, label="Train R²", color="#94a3b8"
    )
    bars4 = axes[1].bar(
        x + width / 2, test_r2_vals, width, label="Test R²", color="#6366f1"
    )
    axes[1].set_title("Коэффициент детерминации R² (больше — лучше)", fontsize=11)
    axes[1].set_ylabel("R²")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend()

    for bar in list(bars3) + list(bars4):
        height = bar.get_height()
        axes[1].annotate(
            f"{height:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle(
        "Сравнение моделей MLflow на подготовленном датасете Wine Quality (data-v2)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()

    output_path = Path("docs/images/experiments_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to {output_path}")


if __name__ == "__main__":
    main()
