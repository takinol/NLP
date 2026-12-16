"""训练与评估编排：供主实验脚本与扩展脚本复用的高层流程。"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Config
from .metrics import build_predictions_df, compute_metrics, majority_baseline, metric_row
from .models.embedding import EmbeddingFeatureExtractor, EmbeddingLogReg
from .models.tfidf import TfidfLogReg
from .utils import ensure_dir, get_logger, runtime_info, save_json

logger = get_logger(__name__)

SUPPORTED_MODELS = ("majority", "tfidf", "embedding", "transformer")


def save_evaluation(
    run_dir: str | Path,
    probs: np.ndarray,
    frame: pd.DataFrame,
    label_names: Sequence[str],
    model_name: str,
    dataset: str,
    setting: str,
    split: str,
    meta: Optional[Dict] = None,
    save_predictions: bool = True,
    gold_col: str = "label",
) -> Dict:
    """计算指标并写入 run_dir/metrics.json 与 predictions_{split}.csv。"""
    run_dir = ensure_dir(run_dir)
    probs = np.asarray(probs, dtype=np.float32)
    m = compute_metrics(frame[gold_col].astype(int).to_numpy(), probs.argmax(axis=1), label_names)
    payload = {
        "model": model_name,
        "dataset": dataset,
        "setting": setting,
        "split": split,
        "label_names": list(label_names),
        **m,
        "meta": meta or {},
    }
    save_json(payload, run_dir / "metrics.json")
    if save_predictions:
        pred_df = build_predictions_df(frame, probs, label_names, model_name, gold_col=gold_col)
        pred_df.to_csv(run_dir / f"predictions_{split}.csv", index=False, encoding="utf-8-sig")
    r = metric_row(m)
    logger.info(
        "[%s/%s/%s] n=%d acc=%.4f macro_f1=%.4f macro_P=%.4f macro_R=%.4f",
        setting,
        model_name,
        dataset,
        r["n"],
        r["accuracy"],
        r["macro_f1"],
        r["macro_precision"],
        r["macro_recall"],
    )
    return payload


def _run_embedding_lr(
    cfg: Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_names: Sequence[str],
    device,
    label_col: str = "label",
    seed: Optional[int] = None,
) -> tuple[np.ndarray, EmbeddingLogReg, Dict]:
    """编码 + 训练 LR，返回测试集概率、LR 对象与元信息。"""
    extractor = EmbeddingFeatureExtractor(cfg.embedding, device=device, cache_dir=cfg.cache_dir)
    X_train = extractor.transform(train_df)
    X_val = extractor.transform(val_df) if len(val_df) else None
    X_test = extractor.transform(test_df)
    lr = EmbeddingLogReg(cfg.embedding, seed=cfg.seed if seed is None else seed)
    lr.fit(
        X_train,
        train_df[label_col].astype(int).to_numpy(),
        X_val,
        val_df[label_col].astype(int).to_numpy() if X_val is not None else None,
        label_names=label_names,
    )
    probs = lr.predict_proba(X_test)
    meta = {
        "embedding_model": cfg.embedding.model_name,
        "pair_feature": cfg.embedding.pair_feature,
        "best_C": lr.best_C_,
        "tuning": lr.tuning_,
        "feature_dim": int(X_train.shape[1]),
    }
    return probs, lr, meta


def train_and_eval_model(
    model: str,
    cfg: Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_names: Sequence[str],
    run_dir: str | Path,
    dataset: str,
    setting: str,
    device,
    label_col: str = "label",
    save_artifact: bool = True,
) -> Dict:
    """在指定数据划分上训练一个模型并评估测试集，产物写入 run_dir。

    model ∈ {majority, tfidf, embedding, transformer}
    """
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"未知模型 {model}，可选: {SUPPORTED_MODELS}")
    run_dir = ensure_dir(run_dir)
    meta: Dict = {"seed": cfg.seed, "runtime": runtime_info(device)}

    if model == "majority":
        pred, probs = majority_baseline(
            train_df[label_col].astype(int).to_numpy(), len(test_df), label_names
        )
        meta["majority_label"] = int(pred[0]) if len(pred) else -1
        meta["majority_label_name"] = label_names[meta["majority_label"]] if len(pred) else ""
    elif model == "tfidf":
        clf = TfidfLogReg(cfg.tfidf, seed=cfg.seed)
        clf.fit(train_df, label_col=label_col, valid_df=val_df if len(val_df) else None, label_names=label_names)
        probs = clf.predict_proba(test_df)
        meta.update({"best_params": clf.best_params_, "tuning": clf.tuning_})
        if save_artifact:
            clf.save(run_dir / "model")
    elif model == "embedding":
        probs, lr_obj, emb_meta = _run_embedding_lr(
            cfg, train_df, val_df, test_df, label_names, device, label_col=label_col
        )
        meta.update(emb_meta)
        if save_artifact:
            lr_obj.save(run_dir / "model")
            save_json({"embedding_config": asdict(cfg.embedding)}, run_dir / "model" / "extractor_meta.json")
        if save_artifact:
            lr_obj.save(run_dir / "model")
            save_json({"embedding_config": asdict(cfg.embedding)}, run_dir / "model" / "extractor_meta.json")
    elif model == "transformer":
        from .models.transformer import TransformerClassifier

        clf = TransformerClassifier(
            cfg.transformer,
            num_labels=len(label_names),
            seed=cfg.seed,
            device=str(device),
            cache_dir=cfg.cache_dir,
            label_names=label_names,
        )
        clf.fit(train_df, val_df, label_col=label_col)
        probs = clf.predict_proba(test_df, label_col=label_col)
        meta.update(
            {
                "transformer_model": cfg.transformer.model_name,
                "max_length": cfg.transformer.max_length,
                "best_epoch": clf.best_epoch_,
                "precision": clf.precision_,
                "history": clf.history_,
            }
        )
        if save_artifact and cfg.transformer.save_model:
            clf.save(run_dir / "model", extra_meta={"dataset": dataset, "setting": setting})
    else:  # pragma: no cover
        raise ValueError(model)

    payload = save_evaluation(
        run_dir,
        probs,
        test_df,
        label_names,
        model_name=model,
        dataset=dataset,
        setting=setting,
        split="test",
        meta=meta,
    )
    payload["val_n"] = int(len(val_df))
    save_json(payload, run_dir / "metrics.json")
    return payload


def remap_probs(
    src_probs: np.ndarray, label_map: Dict[int, int], n_target_classes: int
) -> np.ndarray:
    """把源任务类别概率按标签映射聚合到目标任务类别空间（用于直接迁移）。"""
    src_probs = np.asarray(src_probs, dtype=np.float32)
    n_src = src_probs.shape[1]
    missing = [i for i in range(n_src) if i not in label_map]
    if missing:
        raise ValueError(f"direct_label_map 缺少源类别: {missing}")
    out = np.zeros((src_probs.shape[0], n_target_classes), dtype=np.float32)
    for src_i, tgt_j in label_map.items():
        if not (0 <= int(tgt_j) < n_target_classes):
            raise ValueError(f"direct_label_map 的目标 id 越界: {src_i}->{tgt_j}, 目标类别数={n_target_classes}")
        out[:, int(tgt_j)] += src_probs[:, int(src_i)]
    return out
