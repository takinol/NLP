"""汇总所有实验结果，生成可直接粘贴到论文/报告中的 Markdown 表格与混淆矩阵图。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import Config
from .plots import plot_confusion_matrix
from .utils import ensure_dir, get_logger, load_json

logger = get_logger(__name__)

MODEL_DISPLAY = {
    "majority": "多数类基线",
    "tfidf": "TF-IDF + LR",
    "embedding": "Sentence-Transformer + LR",
    "transformer": "Transformer 微调",
}


def _fmt(v: Optional[float], digits: int = 4) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def _load_metrics(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return load_json(path)
    except Exception:
        return None


def _scan(root: Path) -> Dict[str, Dict]:
    out = {}
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        m = _load_metrics(d / "metrics.json") if d.is_dir() else None
        if m is not None:
            out[d.name] = m
    return out


def build_report_tables(cfg: Config) -> str:
    out_dir = cfg.output_dir
    fig_dir = ensure_dir(out_dir / "figures")
    lines: List[str] = []
    lines.append("# 期末大作业实验结果汇总（自动生成，可直接引用到报告表格）")
    lines.append("")
    lines.append(f"- 随机种子：{cfg.seed}；配置文件：`configs/config.yaml`；迁移数据集：`{cfg.migration.name}`")
    lines.append("- 所有指标由 `scripts/build_tables.py` 从 `outputs/` 中的 metrics.json 汇总，保证与预测文件一致。")
    lines.append("")

    # ------------------------------------------------------------------
    # 表 1：数据统计
    # ------------------------------------------------------------------
    meta_path = cfg.processed_dir / "meta.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    lines.append("## 表 1 数据统计")
    lines.append("")
    lines.append("| 数据划分 | 样本数 | 标签分布 | 平均问题词数 | 平均回答词数 | 平均问题字符 | 平均回答字符 |")
    lines.append("|---|---|---|---|---|---|---|")
    for key, title in (("source", "QEvasion"), ("migration", cfg.migration.name.upper())):
        sec = (meta.get("stats") or {}).get(key)
        if not sec:
            continue
        names = sec.get("label_names", [])
        for split in ("train", "val", "test"):
            st = sec["splits"][split]
            dist = "，".join(f"{n}: {st['label_counts'].get(n, 0)}" for n in names)
            lines.append(
                f"| {title} {split} | {st['n']} | {dist} | {st['avg_question_tokens']} | "
                f"{st['avg_answer_tokens']} | {st['avg_question_chars']} | {st['avg_answer_chars']} |"
            )
    lines.append("")
    if meta:
        src_leak = (meta.get("stats", {}).get("source") or {}).get("leakage", {})
        mig_leak = (meta.get("stats", {}).get("migration") or {}).get("leakage", {})
        if src_leak:
            lines.append(
                f"- QEvasion 来源泄漏检查：官方 train/test 共享访谈分组（title+date）{src_leak.get('n_overlapping_groups', 0)} 个，"
                f"涉及测试样本 {src_leak.get('test_samples_in_overlapping_groups', 0)} 条"
                f"（{100 * src_leak.get('test_ratio_in_overlapping_groups', 0.0):.1f}%）；"
                f"跨划分完全重复文本对 {src_leak.get('exact_duplicate_pairs_across_train_test', 0)} 对。"
            )
        if mig_leak:
            lines.append(
                f"- {cfg.migration.name.upper()} 来源泄漏检查：跨 train/test 重叠分组 {mig_leak.get('n_overlapping_groups', 0)} 个，"
                f"涉及测试样本 {mig_leak.get('test_samples_in_overlapping_groups', 0)} 条；"
                f"跨划分完全重复文本对 {mig_leak.get('exact_duplicate_pairs_across_train_test', 0)} 对。"
            )
        src_cl = (meta.get("stats", {}).get("source") or {}).get("cleaning", {})
        if src_cl:
            lines.append(f"- QEvasion 清洗记录：{json.dumps(src_cl, ensure_ascii=False)}")
        mig_cl = (meta.get("stats", {}).get("migration") or {}).get("cleaning", {})
        if mig_cl:
            lines.append(f"- 迁移数据清洗记录：{json.dumps(mig_cl, ensure_ascii=False)}")
        lines.append("")

    # ------------------------------------------------------------------
    # 表 2：训练配置
    # ------------------------------------------------------------------
    src_metrics = _scan(out_dir / "source")
    lines.append("## 表 2 训练配置记录")
    lines.append("")
    lines.append("| 模型 | 文本表示 / 向量维度 | 最大长度 | 学习率 | 训练轮数 | 随机种子 | 其他 |")
    lines.append("|---|---|---|---|---|---|---|")
    tf_meta = (src_metrics.get("tfidf") or {}).get("meta", {})
    if tf_meta:
        bp = tf_meta.get("best_params", {})
        lines.append(
            f"| TF-IDF + LR | TF-IDF(ngram={bp.get('ngram_range')}, 维度 {bp.get('n_features')}) | 不限（词袋） | - | - | {cfg.seed} | "
            f"C={bp.get('C')}，class_weight={bp.get('class_weight')} |"
        )
    else:
        lines.append("| TF-IDF + LR | TF-IDF | - | - | - | - | 尚未运行 |")
    emb_meta = (src_metrics.get("embedding") or {}).get("meta", {})
    if emb_meta:
        lines.append(
            f"| Sentence-Transformer + LR | {emb_meta.get('embedding_model')}（{emb_meta.get('feature_dim')} 维，{emb_meta.get('pair_feature')}） | "
            f"{cfg.embedding.max_seq_length} | -（编码器冻结） | - | {cfg.seed} | LR C={emb_meta.get('best_C')}，class_weight={cfg.embedding.class_weight} |"
        )
    else:
        lines.append("| Sentence-Transformer + LR | - | - | - | - | - | 尚未运行 |")
    tr_meta = (src_metrics.get("transformer") or {}).get("meta", {})
    if tr_meta:
        lines.append(
            f"| Transformer 微调（{tr_meta.get('transformer_model', cfg.transformer.model_name)}） | 上下文表示（[CLS]） | "
            f"{tr_meta.get('max_length', cfg.transformer.max_length)} | {cfg.transformer.learning_rate} | "
            f"最多 {cfg.transformer.num_epochs}（早停，最佳 epoch={tr_meta.get('best_epoch')}） | {cfg.seed} | "
            f"batch={cfg.transformer.train_batch_size}，AdamW，warmup={cfg.transformer.warmup_ratio}，precision={tr_meta.get('precision')} |"
        )
    else:
        lines.append("| Transformer 微调 | - | - | - | - | - | 尚未运行 |")
    lines.append("")

    # ------------------------------------------------------------------
    # 表 3：源任务模型总体性能
    # ------------------------------------------------------------------
    lines.append("## 表 3 模型总体性能（QEvasion 官方测试集）")
    lines.append("")
    lines.append("| 模型 | n | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in ("majority", "tfidf", "embedding", "transformer"):
        r = src_metrics.get(m)
        if not r:
            continue
        lines.append(
            f"| {MODEL_DISPLAY[m]} | {r['n']} | {_fmt(r['accuracy'])} | {_fmt(r['macro_precision'])} | "
            f"{_fmt(r['macro_recall'])} | {_fmt(r['macro_f1'])} | {_fmt(r['weighted_f1'])} |"
        )
    lines.append("")

    # 最佳模型 + 表 4 类别级 + 混淆矩阵图
    best_name = None
    best_f1 = -1.0
    for m, r in src_metrics.items():
        if m == "majority":
            continue
        if float(r.get("macro_f1", -1)) > best_f1:
            best_name, best_f1 = m, float(r["macro_f1"])
    if best_name:
        best = src_metrics[best_name]
        lines.append(f"### 表 4 最佳模型类别级结果（{MODEL_DISPLAY.get(best_name, best_name)}，Macro-F1={best['macro_f1']:.4f}）")
        lines.append("")
        lines.append("| 类别 | 样本数 | Precision | Recall | F1 |")
        lines.append("|---|---|---|---|---|")
        for cname in best.get("label_names", []):
            pc = best["per_class"][cname]
            lines.append(
                f"| {cname} | {pc['support']} | {_fmt(pc['precision'])} | {_fmt(pc['recall'])} | {_fmt(pc['f1'])} |"
            )
        lines.append("")
        for m, r in src_metrics.items():
            if m == "majority":
                continue
            cm_info = r["confusion_matrix"]
            plot_confusion_matrix(
                cm_info["matrix"], cm_info["labels"], fig_dir / f"confusion_source_{m}.png",
                title=f"QEvasion test - {m} (macro-F1={r['macro_f1']:.4f})",
            )
        lines.append("")

    # ------------------------------------------------------------------
    # 表 7：迁移对比
    # ------------------------------------------------------------------
    lines.append("## 表 7 原任务与迁移任务对比")
    lines.append("")
    lines.append("| 实验设置 | 训练数据 | 评估数据 | Accuracy | Macro-F1 | 备注 |")
    lines.append("|---|---|---|---|---|---|")
    if best_name:
        b = src_metrics[best_name]
        lines.append(
            f"| 原方法基线（{MODEL_DISPLAY.get(best_name, best_name)}） | QEvasion train(+val) | QEvasion test | "
            f"{_fmt(b['accuracy'])} | {_fmt(b['macro_f1'])} | 源标签空间（3 类） |"
        )
    adapted = _scan(out_dir / "transfer" / "adapted")
    direct = _scan(out_dir / "transfer" / "direct")
    mig_up = cfg.migration.name.upper()
    if "majority" in adapted:
        r = adapted["majority"]
        lines.append(
            f"| 迁移数据多数类基线 | {mig_up} train 多数类 | {mig_up} test | {_fmt(r['accuracy'])} | {_fmt(r['macro_f1'])} | 目标标签空间（{len(r['label_names'])} 类） |"
        )
    for m in ("tfidf", "embedding", "transformer"):
        if m in direct:
            r = direct[m]
            lines.append(
                f"| 直接迁移（{MODEL_DISPLAY.get(m, m)}） | QEvasion train（源模型） | {mig_up} test | "
                f"{_fmt(r['accuracy'])} | {_fmt(r['macro_f1'])} | zero-shot，仅按标签映射聚合概率 |"
            )
    for m in ("tfidf", "embedding", "transformer"):
        if m in adapted:
            r = adapted[m]
            lines.append(
                f"| 适配后训练（{MODEL_DISPLAY.get(m, m)}） | {mig_up} train（+val 选模） | {mig_up} test | "
                f"{_fmt(r['accuracy'])} | {_fmt(r['macro_f1'])} | 目标域重新训练/微调 |"
            )
    lines.append("")
    direct_root = out_dir / "transfer" / "direct"
    if direct_root.exists():
        for m, r in direct.items():
            cm_info = r["confusion_matrix"]
            plot_confusion_matrix(
                cm_info["matrix"], cm_info["labels"], fig_dir / f"confusion_direct_{m}.png",
                title=f"{mig_up} test direct transfer - {m} (macro-F1={r['macro_f1']:.4f})",
            )
    for m, r in adapted.items():
        if m == "majority":
            continue
        cm_info = r["confusion_matrix"]
        plot_confusion_matrix(
            cm_info["matrix"], cm_info["labels"], fig_dir / f"confusion_adapted_{m}.png",
            title=f"{mig_up} test adapted - {m} (macro-F1={r['macro_f1']:.4f})",
        )
    lines.append("")

    # ------------------------------------------------------------------
    # 扩展一：标签层级
    # ------------------------------------------------------------------
    hier_path = out_dir / "extensions" / "label_hierarchy" / "results.json"
    if hier_path.exists():
        h = load_json(hier_path)
        hs = h["hierarchy_stats"]
        lines.append("## 扩展一：标签层级结果")
        lines.append("")
        lines.append(
            f"- train 标注样本 {hs['n_train_labeled']} 条；层级一致性（每个细类只对应唯一粗类）= **{hs['consistency_rate']:.4f}**，"
            f"违例 {hs['n_violations']} 条。"
        )
        mapping_str = "；".join(f"{k}→{v}" for k, v in hs["mapping_fine_name_to_coarse_name"].items())
        lines.append(f"- 由数据归纳的层级映射：{mapping_str}")
        lines.append("")
        lines.append("| 模型 | 直接三分类 Acc | 直接三分类 Macro-F1 | 先细后粗（边际化）Acc | 先细后粗（边际化）Macro-F1 | 细粒度九分类 Macro-F1 |")
        lines.append("|---|---|---|---|---|---|")
        for entry in h["models"]:
            lines.append(
                f"| {MODEL_DISPLAY.get(entry['model'], entry['model'])} | {_fmt(entry['direct_coarse']['accuracy'])} | "
                f"{_fmt(entry['direct_coarse']['macro_f1'])} | {_fmt(entry['hier_coarse_marginal']['accuracy'])} | "
                f"{_fmt(entry['hier_coarse_marginal']['macro_f1'])} | {_fmt(entry['hier_fine']['macro_f1'])} |"
            )
        lines.append("")
        lines.append("> 说明：以上结果在 QEvasion 验证集（val）上评估，因为官方 test 未提供 evasion_label。")
        lines.append("")

    # ------------------------------------------------------------------
    # 扩展二：数据效率
    # ------------------------------------------------------------------
    de_path = out_dir / "extensions" / "data_efficiency" / "results_summary.csv"
    if de_path.exists():
        df = pd.read_csv(de_path)
        lines.append("## 扩展二：数据效率结果（目标域迁移数据）")
        lines.append("")
        lines.append(f"- 数据量：train pool={int(df['n_train'].max())} 条（100%），每个比例重复 {int(df['runs'].max())} 个随机种子，报告均值 ± 标准差。")
        lines.append("")
        lines.append("| 模型 | 比例 | n_train | Accuracy（均值±标准差） | Macro-F1（均值±标准差） | 相对 100% Macro-F1 |")
        lines.append("|---|---|---|---|---|---|")
        for _, r in df.sort_values(["model", "fraction"]).iterrows():
            rel = r.get("macro_f1_relative_to_full")
            rel_s = "-" if pd.isna(rel) else f"{rel:.2%}"
            lines.append(
                f"| {MODEL_DISPLAY.get(r['model'], r['model'])} | {r['fraction']:.0%} | {int(r['n_train'])} | "
                f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | {r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} | {rel_s} |"
            )
        lines.append("")
    lines.append("")
    text = "\n".join(lines) + "\n"
    out_path = out_dir / "report_tables.md"
    out_path.write_text(text, encoding="utf-8")
    logger.info("结果汇总表已写入 %s", out_path)
    return text
