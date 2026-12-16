"""期末大作业扩展实验：
1) 标签层级（label hierarchy）：clarity(3 粗) x evasion(9 细) 的一致性与“先细后粗”两级分类；
2) 数据效率（data efficiency）：迁移数据上 10% / 30% / 100% 标注量对比。
两项扩展任选其一即可满足作业要求，这里全部实现，运行脚本时用 --extension 选择。
"""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Config
from .experiment import save_evaluation
from .metrics import compute_metrics, metric_row
from .models.embedding import EmbeddingFeatureExtractor, EmbeddingLogReg
from .models.tfidf import TfidfLogReg
from .plots import plot_hierarchy_heatmap, plot_learning_curve
from .utils import ensure_dir, get_logger, runtime_info, save_json

logger = get_logger(__name__)


# ===========================================================================
# 扩展一：标签层级
# ===========================================================================
def analyze_hierarchy(train_df: pd.DataFrame, coarse_names: Sequence[str], fine_names: Sequence[str]) -> tuple[pd.DataFrame, Dict]:
    """在 train 上统计 clarity x evasion 交叉表、层级映射与一致性。"""
    n_c, n_f = len(coarse_names), len(fine_names)
    ct = pd.crosstab(train_df["label"], train_df["fine_label"]).reindex(
        index=range(n_c), columns=range(n_f), fill_value=0
    )
    ct.index = list(coarse_names)
    ct.columns = list(fine_names)

    mapping: Dict[int, int] = {}
    purity: Dict[str, Dict] = {}
    max_sum = 0
    total = int(ct.to_numpy().sum())
    for j, fine_name in enumerate(fine_names):
        col = ct.iloc[:, j].to_numpy()
        col_sum = int(col.sum())
        best_i = int(np.argmax(col)) if col_sum else -1
        mapping[j] = best_i
        max_sum += int(col.max()) if col_sum else 0
        purity[fine_name] = {
            "count": col_sum,
            "majority_clarity": coarse_names[best_i] if col_sum else None,
            "majority_count": int(col.max()) if col_sum else 0,
            "purity": round(float(col.max() / col_sum), 4) if col_sum else None,
            "clarity_breakdown": {coarse_names[i]: int(col[i]) for i in range(n_c) if col[i] > 0},
        }

    # 逐样本一致性：该 evasion 的多数 clarity 是否等于真实 clarity
    code_to_name = {j: fine_names[j] for j in range(n_f)}
    expected = train_df["fine_label"].map(mapping)
    n_viol = int((expected != train_df["label"]).sum())
    stats = {
        "n_train_labeled": total,
        "n_coarse": n_c,
        "n_fine": n_f,
        "consistency_rate": round(float(max_sum / total), 4) if total else 0.0,
        "n_violations": n_viol,
        "mapping_fine_id_to_coarse_id": {str(k): int(v) for k, v in mapping.items()},
        "mapping_fine_name_to_coarse_name": {
            code_to_name[j]: (coarse_names[mapping[j]] if mapping[j] >= 0 else None) for j in range(n_f)
        },
        "per_fine_label": purity,
        "note": "train 中每个 evasion_label 都只对应唯一 clarity_label 时 consistency_rate=1.0",
    }
    return ct, stats


def run_label_hierarchy(cfg: Config, source_frames: Dict[str, pd.DataFrame], meta: Dict, out_dir: str | Path, device) -> Dict:
    out_dir = ensure_dir(out_dir)
    fig_dir = ensure_dir(out_dir / "figures")
    coarse_names = list(meta["source"]["label_names"])
    fine_names = list(meta["source"].get("fine_label_names") or []) or list(
        (meta.get("stats", {}).get("source", {}) or {}).get("fine_label_names") or []
    )
    if not fine_names:
        raise RuntimeError("meta 中缺少 fine_label_names，请重新运行 prepare_data.py")

    train = source_frames["train"]
    val = source_frames["val"]
    train_lab = train.loc[train["fine_label"] >= 0].reset_index(drop=True)
    val_lab = val.loc[val["fine_label"] >= 0].reset_index(drop=True)
    if not len(train_lab) or not len(val_lab):
        raise RuntimeError("QEvasion train/val 缺少 evasion_label，无法做标签层级实验")

    ct, hstats = analyze_hierarchy(train_lab, coarse_names, fine_names)
    ct.to_csv(out_dir / "crosstab_clarity_x_evasion.csv", encoding="utf-8-sig")
    save_json(hstats, out_dir / "hierarchy_stats.json")
    plot_hierarchy_heatmap(ct, fig_dir / "hierarchy_crosstab.png")
    logger.info(
        "标签层级一致性: %.4f (violations=%d / %d); 映射=%s",
        hstats["consistency_rate"],
        hstats["n_violations"],
        hstats["n_train_labeled"],
        hstats["mapping_fine_name_to_coarse_name"],
    )

    mapping = {int(k): int(v) for k, v in hstats["mapping_fine_id_to_coarse_id"].items()}
    results: List[Dict] = []

    for model_name in cfg.extensions.label_hierarchy.models:
        if model_name not in {"tfidf", "transformer"}:
            raise ValueError(f"label_hierarchy.models 仅支持 tfidf / transformer，得到 {model_name}")
        logger.info("=== 标签层级实验: model=%s ===", model_name)
        model_dir = out_dir / model_name

        if model_name == "tfidf":
            direct = TfidfLogReg(cfg.tfidf, seed=cfg.seed)
            direct.fit(train_lab, label_col="label", valid_df=val_lab, label_names=coarse_names)
            probs_direct = direct.predict_proba(val_lab)

            fine = TfidfLogReg(cfg.tfidf, seed=cfg.seed)
            fine.fit(train_lab, label_col="fine_label", valid_df=val_lab, label_names=fine_names)
            probs_fine = fine.predict_proba(val_lab)
            extra_meta = {"direct_best_params": direct.best_params_, "fine_best_params": fine.best_params_}
        else:
            from .models.transformer import TransformerClassifier

            direct = TransformerClassifier(
                cfg.transformer, num_labels=len(coarse_names), seed=cfg.seed, device=str(device),
                cache_dir=cfg.cache_dir, label_names=coarse_names,
            )
            direct.fit(train_lab, val_lab, label_col="label")
            probs_direct = direct.predict_proba(val_lab, label_col="label")

            fine = TransformerClassifier(
                cfg.transformer, num_labels=len(fine_names), seed=cfg.seed, device=str(device),
                cache_dir=cfg.cache_dir, label_names=fine_names,
            )
            fine.fit(train_lab, val_lab, label_col="fine_label")
            probs_fine = fine.predict_proba(val_lab, label_col="fine_label")
            extra_meta = {
                "direct_best_epoch": direct.best_epoch_,
                "fine_best_epoch": fine.best_epoch_,
                "runtime": runtime_info(device),
            }

        # 细粒度 -> 粗粒度：概率边际化（把同一粗类下的细类概率相加）
        n_c = len(coarse_names)
        probs_coarse_marg = np.zeros((len(val_lab), n_c), dtype=np.float32)
        for j in range(len(fine_names)):
            c = mapping.get(j, -1)
            if 0 <= c < n_c:
                probs_coarse_marg[:, c] += probs_fine[:, j]
        row_sum = probs_coarse_marg.sum(axis=1, keepdims=True)
        probs_coarse_marg = np.divide(probs_coarse_marg, row_sum, out=np.zeros_like(probs_coarse_marg), where=row_sum > 0)

        # 先 argmax 细类再映射到粗类
        fine_pred = probs_fine.argmax(axis=1)
        coarse_pred_from_argmax = np.array([mapping.get(int(f), -1) for f in fine_pred], dtype=int)
        valid_mask = coarse_pred_from_argmax >= 0
        # 对缺失映射（理论上不存在）回退到边际化预测
        fallback = probs_coarse_marg.argmax(axis=1)
        coarse_pred_from_argmax = np.where(valid_mask, coarse_pred_from_argmax, fallback)

        common_meta = {
            "seed": cfg.seed,
            "n_train": int(len(train_lab)),
            "n_eval": int(len(val_lab)),
            "eval_split": "val (QEvasion 官方 test 无 evasion_label)",
            **extra_meta,
        }
        p_direct = save_evaluation(
            model_dir / "direct_coarse", probs_direct, val_lab, coarse_names,
            model_name=model_name, dataset="qevasion_val", setting="hierarchy_direct_coarse",
            split="val", meta=common_meta, gold_col="label",
        )
        p_fine = save_evaluation(
            model_dir / "hier_fine", probs_fine, val_lab, fine_names,
            model_name=model_name, dataset="qevasion_val", setting="hierarchy_hier_fine",
            split="val", meta=common_meta, gold_col="fine_label",
        )
        p_marg = save_evaluation(
            model_dir / "hier_coarse_marginal", probs_coarse_marg, val_lab, coarse_names,
            model_name=model_name, dataset="qevasion_val", setting="hierarchy_fine_to_coarse_marginal",
            split="val", meta=common_meta, gold_col="label",
        )
        m_argmax = compute_metrics(val_lab["label"].astype(int).to_numpy(), coarse_pred_from_argmax, coarse_names)

        entry = {
            "model": model_name,
            "direct_coarse": metric_row(p_direct),
            "hier_fine": metric_row(p_fine),
            "hier_coarse_marginal": metric_row(p_marg),
            "hier_coarse_argmax": metric_row(m_argmax),
            "fine_macro_f1_note": "9 类细粒度 Macro-F1 显著低于 3 类粗粒度，说明细粒度边界更模糊",
        }
        results.append(entry)
        logger.info(
            "[%s] direct coarse macro_f1=%.4f | hier coarse(marg)=%.4f | hier fine macro_f1=%.4f",
            model_name,
            entry["direct_coarse"]["macro_f1"],
            entry["hier_coarse_marginal"]["macro_f1"],
            entry["hier_fine"]["macro_f1"],
        )

    summary = {"hierarchy_stats": hstats, "models": results, "coarse_label_names": coarse_names, "fine_label_names": fine_names}
    save_json(summary, out_dir / "results.json")
    return summary


# ===========================================================================
# 扩展二：数据效率
# ===========================================================================
def run_data_efficiency(
    cfg: Config,
    migration_frames: Dict[str, pd.DataFrame],
    label_names: Sequence[str],
    migration_name: str,
    out_dir: str | Path,
    device,
) -> Dict:
    from .data.prepare import stratified_subsample_positions

    out_dir = ensure_dir(out_dir)
    fig_dir = ensure_dir(out_dir / "figures")
    train, val, test = migration_frames["train"], migration_frames["val"], migration_frames["test"]
    y_train = train["label"].astype(int).to_numpy()
    y_val = val["label"].astype(int).to_numpy()
    n_classes = len(label_names)
    de_cfg = cfg.extensions.data_efficiency
    fractions = sorted(float(f) for f in de_cfg.fractions)
    seeds = [int(s) for s in de_cfg.seeds]
    logger.info(
        "数据效率实验: dataset=%s train_pool=%d val=%d test=%d fractions=%s seeds=%s models=%s",
        migration_name, len(train), len(val), len(test), fractions, seeds, de_cfg.models,
    )

    rows: List[Dict] = []

    def record(model: str, fraction: float, seed: int, n_train: int, probs: np.ndarray, elapsed: float, extra: Optional[Dict] = None) -> None:
        m = compute_metrics(test["label"].astype(int).to_numpy(), probs.argmax(axis=1), label_names)
        row = {
            "model": model,
            "fraction": float(fraction),
            "seed": int(seed),
            "n_train": int(n_train),
            **metric_row(m),
            "train_seconds": round(float(elapsed), 2),
        }
        if extra:
            row.update(extra)
        rows.append(row)
        logger.info(
            "  [%s | %.0f%% | seed=%d | n=%d] acc=%.4f macro_f1=%.4f (%.1fs)",
            model, fraction * 100, seed, n_train, row["accuracy"], row["macro_f1"], elapsed,
        )

    # ---------------- TF-IDF + LR ----------------
    if "tfidf" in de_cfg.models:
        tf_cfg = copy.deepcopy(cfg.tfidf)
        tf_cfg.tune_on_val = False  # 各比例统一使用固定超参，避免小样本上网格搜索过拟合
        for frac in fractions:
            for seed in seeds:
                start = time.perf_counter()
                n = max(n_classes, int(round(frac * len(train))))
                pos = stratified_subsample_positions(y_train, n, seed)
                sub = train.iloc[pos].reset_index(drop=True)
                clf = TfidfLogReg(tf_cfg, seed=seed)
                clf.fit(sub, label_col="label", valid_df=val, label_names=label_names)
                probs = clf.predict_proba(test)
                record("tfidf", frac, seed, len(sub), probs, time.perf_counter() - start)

    # ---------------- Sentence-Transformer + LR ----------------
    if "embedding" in de_cfg.models:
        start_all = time.perf_counter()
        extractor = EmbeddingFeatureExtractor(cfg.embedding, device=device, cache_dir=cfg.cache_dir)
        X_train = extractor.transform(train)
        X_val = extractor.transform(val)
        X_test = extractor.transform(test)
        logger.info("句向量编码完成(只编码一次): train=%s val=%s test=%s, %.1fs",
                    X_train.shape, X_val.shape, X_test.shape, time.perf_counter() - start_all)
        for frac in fractions:
            for seed in seeds:
                start = time.perf_counter()
                n = max(n_classes, int(round(frac * len(train))))
                pos = stratified_subsample_positions(y_train, n, seed)
                lr = EmbeddingLogReg(cfg.embedding, seed=seed)
                lr.fit(X_train[pos], y_train[pos], X_val, y_val, label_names=label_names)
                probs = lr.predict_proba(X_test)
                record("embedding", frac, seed, len(pos), probs, time.perf_counter() - start)

    # ---------------- Transformer 微调 ----------------
    if "transformer" in de_cfg.models:
        from .models.transformer import TransformerClassifier

        for frac in fractions:
            for seed in seeds:
                start = time.perf_counter()
                n = max(n_classes, int(round(frac * len(train))))
                pos = stratified_subsample_positions(y_train, n, seed)
                sub = train.iloc[pos].reset_index(drop=True)
                clf = TransformerClassifier(
                    cfg.transformer, num_labels=n_classes, seed=seed, device=str(device),
                    cache_dir=cfg.cache_dir, label_names=label_names,
                )
                clf.fit(sub, val, label_col="label")
                probs = clf.predict_proba(test, label_col="label")
                record(
                    "transformer", frac, seed, len(sub), probs, time.perf_counter() - start,
                    extra={"best_epoch": clf.best_epoch_},
                )

    raw = pd.DataFrame(rows).sort_values(["model", "fraction", "seed"]).reset_index(drop=True)
    raw.to_csv(out_dir / "results_raw.csv", index=False, encoding="utf-8-sig")

    agg = {}
    for metric in ("accuracy", "macro_f1", "macro_precision", "macro_recall"):
        agg[f"{metric}_mean"] = (metric, "mean")
        agg[f"{metric}_std"] = (metric, "std")
    summary = (
        raw.groupby(["model", "fraction"], as_index=False)
        .agg(n_train=("n_train", "first"), runs=("seed", "count"), **agg)
        .sort_values(["model", "fraction"])
        .reset_index(drop=True)
    )
    for col in summary.columns:
        if col.endswith("_std"):
            summary[col] = summary[col].fillna(0.0)
    summary.to_csv(out_dir / "results_summary.csv", index=False, encoding="utf-8-sig")
    plot_learning_curve(summary, fig_dir / "data_efficiency_curve.png", metric="macro_f1")

    # 相对 100% 数据的保持率
    full = summary.loc[summary["fraction"] == max(fractions)].set_index("model")["macro_f1_mean"].to_dict()
    summary["macro_f1_relative_to_full"] = [
        round(float(v / full[m]), 4) if m in full and full[m] else None
        for m, v in zip(summary["model"], summary["macro_f1_mean"])
    ]
    summary.to_csv(out_dir / "results_summary.csv", index=False, encoding="utf-8-sig")

    payload = {
        "dataset": migration_name,
        "fractions": fractions,
        "seeds": seeds,
        "label_names": list(label_names),
        "summary": summary.to_dict(orient="records"),
        "raw": raw.to_dict(orient="records"),
    }
    save_json(payload, out_dir / "results.json")
    logger.info("数据效率实验完成，汇总:\n%s", summary.to_string(index=False))
    return payload
