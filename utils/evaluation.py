"""Model evaluation metrics and visualization generators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    train_time_seconds: float,
    eval_time_seconds: float,
    description: str,
) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, F1-score, per-class metrics, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    precision_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    per_class: List[Dict[str, Any]] = []
    for digit in range(10):
        digit_metrics = report[str(digit)]
        per_class.append(
            {
                "digit": digit,
                "precision": round(float(digit_metrics["precision"]), 4),
                "recall": round(float(digit_metrics["recall"]), 4),
                "f1_score": round(float(digit_metrics["f1-score"]), 4),
                "support": int(digit_metrics["support"]),
            }
        )

    return {
        "name": model_name,
        "description": description,
        "accuracy": round(acc, 4),
        "precision": round(precision_macro, 4),
        "recall": round(recall_macro, 4),
        "f1_score": round(f1_macro, 4),
        "precision_weighted": round(precision_weighted, 4),
        "recall_weighted": round(recall_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "train_time_seconds": round(float(train_time_seconds), 2),
        "eval_time_seconds": round(float(eval_time_seconds), 2),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    output_path: Path,
    title: str = "MLP Confusion Matrix on MNIST Test Set (10,000 Images)",
) -> None:
    """Generate and save a high-contrast dark-themed confusion matrix heatmap PNG."""
    from matplotlib.colors import LinearSegmentedColormap

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    cmap = LinearSegmentedColormap.from_list(
        "mnist_indigo_cyan",
        ["#111827", "#1e293b", "#3730a3", "#4f46e5", "#0284c7", "#22d3ee"],
    )
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1")
    cbar.outline.set_edgecolor("#334155")

    ticks = np.arange(10)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(ticks, color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_yticklabels(ticks, color="#f8fafc", fontsize=11, fontweight="bold")

    # Add subtle cell gridlines for visual separation
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="#334155", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("Predicted Digit", color="#f8fafc", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Digit", color="#f8fafc", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(title, color="#f8fafc", fontsize=13, fontweight="bold", pad=14)

    max_val = float(cm.max()) if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            norm_val = val / max_val
            if norm_val > 0.62:
                text_color = "#090d16"
            elif i != j and val > 0:
                text_color = "#fda4af"  # crisp soft rose for misclassifications
            elif val == 0:
                text_color = "#64748b"  # readable muted slate for zeros
            else:
                text_color = "#f8fafc"

            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold" if (i == j or val > 0) else "normal",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_model_comparison_plot(models_metrics: Dict[str, Dict[str, Any]], output_path: Path) -> None:
    """Generate and save a grouped bar chart comparing MLP, SVM, and KNN."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_keys = ["mlp", "svm", "knn"]
    labels = [models_metrics[k]["name"] for k in model_keys]
    metrics_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#6366f1", "#22d3ee", "#10b981", "#f59e0b"]

    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    for idx, (m_key, m_label, color) in enumerate(zip(metrics_keys, metric_labels, colors)):
        values = [models_metrics[k][m_key] * 100.0 for k in model_keys]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=m_label, color=color, edgecolor="none", zorder=3)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.35,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                color="#e2e8f0",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylim(85, 101.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Score (%)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_title(
        "MNIST Test Set Performance Comparison (MLP vs SVM vs KNN)",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(axis="y", colors="#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8", zorder=0)

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    legend = ax.legend(frameon=True, facecolor="#1e293b", edgecolor="#334155", loc="lower right")
    for text in legend.get_texts():
        text.set_color("#f8fafc")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_metrics_json(payload: Dict[str, Any], output_path: Path) -> None:
    """Persist evaluation metrics JSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
