"""可视化：EDA、混淆矩阵、层级一致性热力图、数据效率学习曲线。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import ensure_dir

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _savefig(fig, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_label_distributions(df: pd.DataFrame, label_names: Sequence[str], path: str | Path) -> Path:
    """有细粒度标注时画两联图（clarity + evasion）；否则只画 clarity 单图。"""
    clarity_counts = df["label"].value_counts().reindex(range(len(label_names))).fillna(0).astype(int)
    if "fine_label_name" in df.columns:
        fine = df.loc[df["fine_label"] >= 0, "fine_label_name"].value_counts()
    else:
        fine = pd.Series(dtype=int)

    if not len(fine):
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.bar(label_names, clarity_counts.values, color=["#4C78A8", "#F58518", "#54A24B"])
        ax.set_title("label distribution")
        ax.set_ylabel("count")
        ax.tick_params(axis="x", rotation=12)
        for i, v in enumerate(clarity_counts.values):
            ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
        return _savefig(fig, path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(label_names, clarity_counts.values, color=["#4C78A8", "#F58518", "#54A24B"])
    axes[0].set_title("(a) clarity_label distribution")
    axes[0].set_ylabel("count")
    axes[0].tick_params(axis="x", rotation=12)
    for i, v in enumerate(clarity_counts.values):
        axes[0].text(i, v, str(v), ha="center", va="bottom", fontsize=9)

    fine = fine.sort_values(ascending=True)
    axes[1].barh(fine.index.tolist(), fine.values, color="#72B7B2")
    axes[1].set_title("(b) evasion_label (fine-grained) distribution")
    axes[1].set_xlabel("count")
    for i, v in enumerate(fine.values):
        axes[1].text(v, i, f" {v}", va="center", fontsize=8)
    return _savefig(fig, path)


def plot_length_distributions(df: pd.DataFrame, label_names: Sequence[str], path: str | Path) -> Path:
    """按 clarity_label 分组的 question / answer 长度（词数）箱线图，回答长度用对数轴。"""
    work = df.copy()
    work["q_tokens"] = work["text_a"].fillna("").astype(str).str.split().str.len()
    work["a_tokens"] = work["text_b"].fillna("").astype(str).str.split().str.len()
    groups_q, groups_a = [], []
    for i in range(len(label_names)):
        sub = work.loc[work["label"] == i]
        groups_q.append(sub["q_tokens"].to_numpy())
        groups_a.append(sub["a_tokens"].to_numpy())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].boxplot(groups_q, tick_labels=list(label_names), showfliers=False)
    axes[0].set_title("(a) question length (words) by clarity_label")
    axes[0].set_ylabel("words")
    axes[0].tick_params(axis="x", rotation=12)

    axes[1].boxplot(groups_a, tick_labels=list(label_names), showfliers=False)
    axes[1].set_yscale("log")
    axes[1].set_title("(b) answer length (words, log scale) by clarity_label")
    axes[1].set_ylabel("words (log)")
    axes[1].tick_params(axis="x", rotation=12)
    return _savefig(fig, path)


def plot_group_distribution(df: pd.DataFrame, path: str | Path, top_n: int = 15) -> Path:
    """按 president 统计样本量（用于分析来源群体不平衡）。"""
    counts = df["president"].fillna("").replace("", "unknown").value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.35 * len(counts) + 1)))
    ax.barh(counts.index[::-1].tolist(), counts.values[::-1], color="#B279A2")
    for i, v in enumerate(counts.values[::-1]):
        ax.text(v, i, f" {v}", va="center", fontsize=8)
    ax.set_xlabel("count")
    ax.set_title("Interview samples by president (train)")
    return _savefig(fig, path)


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    labels: Sequence[str],
    path: str | Path,
    title: str = "Confusion matrix",
    normalize: bool = True,
) -> Path:
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(max(4.8, 0.75 * len(labels) + 2.2), max(4.2, 0.75 * len(labels) + 1.6)))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalized")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = norm[i, j] if normalize else cm[i, j]
            text = f"{value:.2f}\n({int(cm[i, j])})" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if value > 0.55 else "black")
    return _savefig(fig, path)


def plot_learning_curve(summary: pd.DataFrame, path: str | Path, metric: str = "macro_f1") -> Path:
    """summary 需含列: model, fraction, {metric}_mean, {metric}_std。"""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for model in summary["model"].unique():
        sub = summary[summary["model"] == model].sort_values("fraction")
        ax.errorbar(
            sub["fraction"].to_numpy() * 100,
            sub[f"{metric}_mean"].to_numpy(),
            yerr=sub[f"{metric}_std"].fillna(0).to_numpy(),
            marker="o",
            capsize=3,
            label=model,
        )
    ax.set_xlabel("labeled training data (%)")
    ax.set_ylabel(metric)
    ax.set_title(f"Data efficiency on target dataset ({metric})")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend()
    return _savefig(fig, path)


def plot_hierarchy_heatmap(crosstab: pd.DataFrame, path: str | Path) -> Path:
    """clarity (行) × evasion (列) 计数热力图。"""
    values = crosstab.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    im = ax.imshow(values, cmap="YlGnBu", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="count")
    ax.set_xticks(range(crosstab.shape[1]))
    ax.set_yticks(range(crosstab.shape[0]))
    ax.set_xticklabels(crosstab.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(crosstab.index, fontsize=8)
    ax.set_title("clarity_label x evasion_label (train counts)")
    vmax = values.max() if values.size else 1
    for i in range(crosstab.shape[0]):
        for j in range(crosstab.shape[1]):
            v = values[i, j]
            if v > 0:
                ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=8,
                        color="white" if v > vmax * 0.6 else "black")
    return _savefig(fig, path)
