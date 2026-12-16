"""汇总实验结果，生成 outputs/report_tables.md 与混淆矩阵图。

用法: python scripts/build_tables.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.report import build_report_tables
from src.utils import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="生成结果汇总表")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    logger = get_logger("build_tables")
    text = build_report_tables(cfg)
    logger.info("汇总完成，共 %d 行 → %s", len(text.splitlines()), cfg.output_dir / "report_tables.md")


if __name__ == "__main__":
    main()
