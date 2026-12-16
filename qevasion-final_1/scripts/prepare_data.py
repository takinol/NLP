"""准备并缓存处理后数据（QEvasion + 迁移数据集）。

用法: python scripts/prepare_data.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.prepare import ensure_processed
from src.utils import get_logger, seed_everything, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="数据准备：下载、清洗、划分并缓存")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    logger = get_logger("prepare_data")
    seed_everything(cfg.seed)

    data = ensure_processed(cfg)
    meta = data["meta"]
    for key in ("source", "migration"):
        sec = meta["stats"][key]
        name = "QEvasion" if key == "source" else cfg.migration.name
        logger.info("=== %s (%s) ===", name, ", ".join(sec["label_names"]))
        for split in ("train", "val", "test"):
            st = sec["splits"][split]
            logger.info(
                "  %-5s n=%d  label_dist=%s  avg_q_tokens=%.1f  avg_a_tokens=%.1f",
                split, st["n"], st["label_counts"], st["avg_question_tokens"], st["avg_answer_tokens"],
            )
        leak = sec.get("leakage", {})
        if leak:
            logger.info(
                "  来源泄漏检查: 重叠分组=%d, 受影响测试样本=%d (%.1f%%), 跨划分重复对=%d",
                leak.get("n_overlapping_groups", 0),
                leak.get("test_samples_in_overlapping_groups", 0),
                100 * leak.get("test_ratio_in_overlapping_groups", 0.0),
                leak.get("exact_duplicate_pairs_across_train_test", 0),
            )
    logger.info("处理后数据已保存到 %s", cfg.processed_dir)


if __name__ == "__main__":
    main()
