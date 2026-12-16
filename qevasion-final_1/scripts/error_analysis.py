"""误判案例分析：从预测明细中挑选 5 个典型误判样本，输出 Markdown 与 CSV。

用法:
  python scripts/error_analysis.py --config configs/config.yaml
  python scripts/error_analysis.py --config configs/config.yaml --task source --model transformer --n 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import run_error_analysis
from src.config import load_config
from src.utils import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="误判样本分析")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--task", choices=["source", "transfer", "all"], default="all")
    parser.add_argument("--model", default=None, help="默认自动选择测试集 Macro-F1 最高的非 majority 模型")
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    logger = get_logger("error_analysis")
    written = run_error_analysis(cfg.output_dir, task=args.task, model=args.model, n=args.n)
    if not written:
        logger.warning("没有生成误判分析文件（缺少 predictions_test.csv）")
    for p in written:
        logger.info("已生成: %s", p)


if __name__ == "__main__":
    main()
