"""探索性数据分析（EDA）：生成标签分布图、长度分布图、来源分布图与文字摘要。

用法: python scripts/eda.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config
from src.data.prepare import ensure_processed
from src.plots import (
    plot_group_distribution,
    plot_label_distributions,
    plot_length_distributions,
)
from src.utils import ensure_dir, get_logger, seed_everything, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA 图与摘要")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    logger = get_logger("eda")
    seed_everything(cfg.seed)
    data = ensure_processed(cfg)

    fig_dir = ensure_dir(cfg.output_dir / "figures")
    meta = data["meta"]
    src_names = meta["source"]["label_names"]
    mig_names = meta["migration"]["label_names"]
    src_train = data["source"]["train"]
    mig_train = data["migration"]["train"]

    plot_label_distributions(src_train, src_names, fig_dir / "eda_label_distribution.png")
    plot_length_distributions(src_train, src_names, fig_dir / "eda_length_distribution.png")
    plot_group_distribution(src_train, fig_dir / "eda_group_distribution.png")
    plot_label_distributions(mig_train, mig_names, fig_dir / "eda_migration_label_distribution.png")

    src_stats = meta["stats"]["source"]
    mig_stats = meta["stats"]["migration"]
    lines = ["# EDA 摘要（自动计算，供报告写作引用）", ""]
    lines.append("## QEvasion 源任务")
    lines.append("")
    lines.append("| 划分 | n | 类别分布 | 不平衡比(多数/少数) | 问题平均词数 | 回答平均词数 | 回答中位词数 |")
    lines.append("|---|---|---|---|---|---|---|")
    for split in ("train", "val", "test"):
        st = src_stats["splits"][split]
        lines.append(
            f"| {split} | {st['n']} | {st['label_counts']} | {st.get('imbalance_ratio_major_to_minor', '-')} | "
            f"{st['avg_question_tokens']} | {st['avg_answer_tokens']} | {st['median_answer_tokens']} |"
        )
    lines.append("")
    lines.append(f"- 官方 train/test 划分为原始数据保留；train 内部按访谈分组（title+date）划出验证集（val_ratio={cfg.source.val_ratio}），保证同一场发布会不跨 train/val。")
    leak = src_stats["leakage"]
    lines.append(
        f"- 来源泄漏：官方 train 与 test 有 {leak['n_overlapping_groups']} 个重叠访谈分组（title+date），"
        f"覆盖 {leak['test_samples_in_overlapping_groups']} 条测试样本（{100 * leak['test_ratio_in_overlapping_groups']:.1f}%）；"
        f"跨划分完全重复问答对 {leak['exact_duplicate_pairs_across_train_test']} 对。"
    )
    lines.append(f"- 清洗统计：{src_stats['cleaning']}")
    pres = src_train["president"].value_counts()
    lines.append(f"- 总统（来源群体）分布（train）：{pres.to_dict()}")
    lines.append("")
    lines.append("## 迁移数据集 " + cfg.migration.name.upper())
    lines.append("")
    lines.append("| 划分 | n | 类别分布 | 问题平均词数 | 回答平均词数 |")
    lines.append("|---|---|---|---|---|")
    for split in ("train", "val", "test"):
        st = mig_stats["splits"][split]
        lines.append(
            f"| {split} | {st['n']} | {st['label_counts']} | {st['avg_question_tokens']} | {st['avg_answer_tokens']} |"
        )
    lines.append("")
    lines.append(f"- 抽样记录：{mig_stats.get('sampling')}")
    lines.append(f"- 清洗统计：{mig_stats['cleaning']}")
    lines.append("")
    lines.append("## 图件")
    lines.append("")
    for name in (
        "eda_label_distribution.png",
        "eda_length_distribution.png",
        "eda_group_distribution.png",
        "eda_migration_label_distribution.png",
    ):
        lines.append(f"- `outputs/figures/{name}`")
    lines.append("")
    out_md = cfg.output_dir / "eda_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("EDA 图与摘要已输出: %s", fig_dir)
    logger.info("摘要文件: %s", out_md)


if __name__ == "__main__":
    main()
