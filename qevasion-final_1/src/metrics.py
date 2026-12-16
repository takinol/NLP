"""统一评价指标与预测结果表构造。

所有模型（多数类基线、TF-IDF+LR、预训练表示+LR、Transformer 微调）共用本模块，
保证主指标 Macro-F1、辅助指标与混淆矩阵口径完全一致。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: Sequence[str],
) -> Dict:
    """计算 Accuracy、Macro/Weighted P/R/F1、类别级指标与混淆矩阵。"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(len(label_names)))
    k = len(label_names)

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for i, name in enumerate(label_names):
        per_class[name] = {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    # 防止出现意外标签（不在 0..k-1）时静默出错
    if y_true.size and (y_true.min() < 0 or y_true.max() >= k):
        raise ValueError(f"y_true 含越界标签，期望 [0,{k - 1}]")
    if y_pred.size and (y_pred.min() < 0 or y_pred.max() >= k):
        raise ValueError(f"y_pred 含越界标签，期望 [0,{k - 1}]")

    return {
        "n": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true.size else 0.0,
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
        ),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(label_names), "matrix": cm.astype(int).tolist()},
    }


def majority_baseline(
    train_labels: Sequence[int],
    n_test: int,
    label_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """多数类基线：预测训练集众数类别，返回 (pred, probs)。"""
    k = len(label_names)
    train_labels = np.asarray(train_labels, dtype=int)
    counts = np.bincount(train_labels, minlength=k)
    majority = int(np.argmax(counts))
    pred = np.full(n_test, majority, dtype=int)
    probs = np.zeros((n_test, k), dtype=np.float32)
    probs[:, majority] = 1.0
    return pred, probs


def expand_proba(proba: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    """把 sklearn 分类器可能缺类的 predict_proba 对齐到完整标签空间。"""
    proba = np.asarray(proba, dtype=np.float32)
    if proba.ndim != 2 or proba.shape[1] == n_classes:
        return proba
    full = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    for j, cls in enumerate(np.asarray(classes, dtype=int)):
        if 0 <= cls < n_classes:
            full[:, cls] = proba[:, j]
    return full


def build_predictions_df(
    frame: pd.DataFrame,
    probs: np.ndarray,
    label_names: Sequence[str],
    model_name: str,
    gold_col: str = "label",
) -> pd.DataFrame:
    """构造每个样本的 gold / prediction / 各类别概率 明细表。"""
    frame = frame.reset_index(drop=True)
    probs = np.asarray(probs, dtype=np.float32)
    k = len(label_names)
    if probs.shape != (len(frame), k):
        raise ValueError(f"probs 形状应为 {(len(frame), k)}，实际 {probs.shape}")
    gold = frame[gold_col].astype(int).to_numpy()
    pred = probs.argmax(axis=1).astype(int)

    out = pd.DataFrame(
        {
            "id": frame["id"].astype(str).to_numpy(),
            "model": model_name,
            "gold_label": gold,
            "gold_name": [label_names[i] for i in gold],
            "pred_label": pred,
            "pred_name": [label_names[i] for i in pred],
            "confidence": probs.max(axis=1),
            "correct": (pred == gold),
        }
    )
    for col in ("group", "text_a", "text_b"):
        if col in frame.columns:
            out[col] = frame[col].fillna("").astype(str).to_numpy()
    for j, name in enumerate(label_names):
        from .utils import sanitize_name

        out[f"prob_{sanitize_name(name)}"] = probs[:, j]
    return out


def metric_row(m: Dict) -> Dict:
    """从 compute_metrics 结果提炼一行汇总指标。"""
    return {
        "n": m["n"],
        "accuracy": m["accuracy"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"],
        "weighted_f1": m["weighted_f1"],
    }
