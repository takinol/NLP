#!/usr/bin/env bash
# 一键跑完整流程（在项目根目录执行：bash scripts/run_all.sh）
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/config.yaml}"
PYTHON="${PYTHON:-python}"

# 国内云端无法直连 huggingface.co 时取消下一行注释
# export HF_ENDPOINT=https://hf-mirror.com

"$PYTHON" scripts/prepare_data.py --config "$CONFIG"
"$PYTHON" scripts/eda.py --config "$CONFIG"
"$PYTHON" scripts/run_main.py --config "$CONFIG" --stage all
"$PYTHON" scripts/run_extension.py --config "$CONFIG" --extension all
"$PYTHON" scripts/error_analysis.py --config "$CONFIG" --task all --n 5
"$PYTHON" scripts/build_tables.py --config "$CONFIG"

echo "[done] 结果已生成到 outputs/，汇总表见 outputs/report_tables.md"
