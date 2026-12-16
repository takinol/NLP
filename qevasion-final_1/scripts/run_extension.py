"""扩展实验脚本：标签层级 / 数据效率。

用法:
  python scripts/run_extension.py --config configs/config.yaml --extension all
  python scripts/run_extension.py --config configs/config.yaml --extension label_hierarchy
  python scripts/run_extension.py --config configs/config.yaml --extension data_efficiency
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
from src.extensions import run_data_efficiency, run_label_hierarchy
from src.utils import describe_device, get_logger, resolve_device, seed_everything, setup_logging

logger = get_logger("run_extension")


def main() -> None:
    parser = argparse.ArgumentParser(description="扩展实验")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--extension", choices=["label_hierarchy", "data_efficiency", "all"], default="all")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    logger.info("设备: %s", describe_device(device))
    data = ensure_processed(cfg)

    if args.extension in ("label_hierarchy", "all"):
        logger.info("===== 扩展一：标签层级 =====")
        run_label_hierarchy(
            cfg, data["source"], data["meta"],
            out_dir=cfg.output_dir / "extensions" / "label_hierarchy",
            device=device,
        )

    if args.extension in ("data_efficiency", "all"):
        logger.info("===== 扩展二：数据效率 =====")
        run_data_efficiency(
            cfg, data["migration"], data["meta"]["migration"]["label_names"], cfg.migration.name,
            out_dir=cfg.output_dir / "extensions" / "data_efficiency",
            device=device,
        )
    logger.info("扩展实验完成，产物目录: %s", cfg.output_dir / "extensions")


if __name__ == "__main__":
    main()
