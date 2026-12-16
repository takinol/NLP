"""通用工具：随机种子、日志、JSON 序列化、运行环境元信息。"""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def seed_everything(seed: int) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，并开启 cuDNN 确定性。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # torch 在纯 TF-IDF 场景下可不安装（但仍建议装齐）
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sanitize_name(name: str) -> str:
    """把类别名转成可用作列名/文件名的形式。"""
    return re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_") or "class"


def resolve_device(device: str = "auto") -> "Any":
    """解析设备字符串，返回 torch.device；未安装 torch 时回退为 "cpu"。"""
    try:
        import torch
    except ImportError:
        return "cpu"

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.getLogger(__name__).warning("CUDA 不可用，回退到 CPU")
        device = "cpu"
    return torch.device(device)


def describe_device(device: Any) -> str:
    """返回人类可读的设备描述（用于日志与运行元信息）。"""
    try:
        import torch

        if torch.device(device).type == "cuda":
            idx = torch.device(device).index or 0
            name = torch.cuda.get_device_name(idx)
            total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
            cap = torch.cuda.get_device_capability(idx)
            return f"cuda:{idx} {name} ({total_gb:.1f} GB, sm_{cap[0]}{cap[1]})"
    except Exception:
        pass
    return f"cpu ({platform.processor() or 'unknown'})"


def _pkg_version(name: str) -> str:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return "not-installed"


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def runtime_info(device: Any = None) -> dict:
    """收集可复现性所需的运行环境信息。"""
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "command": " ".join(sys.argv),
        "git_commit": _git_commit(),
        "packages": {
            m: _pkg_version(m)
            for m in (
                "numpy",
                "pandas",
                "scipy",
                "sklearn",
                "torch",
                "transformers",
                "datasets",
                "sentence_transformers",
                "pyarrow",
            )
        },
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = str(torch.version.cuda)
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            info["gpu_name"] = torch.cuda.get_device_name(idx)
            info["gpu_capability"] = list(torch.cuda.get_device_capability(idx))
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(idx).total_memory / (1024**3), 2
            )
    except Exception:
        info["cuda_available"] = False
    if device is not None:
        info["device"] = describe_device(device)
    return info


@contextmanager
def timed(label: str, logger: logging.Logger | None = None) -> Iterator[dict]:
    """计时上下文：with timed('xxx', log) as t: ... ; t['seconds'] 为耗时。"""
    record = {"label": label, "seconds": 0.0}
    start = time.perf_counter()
    try:
        yield record
    finally:
        record["seconds"] = round(time.perf_counter() - start, 3)
        if logger is not None:
            logger.info("%s 用时 %.1fs", label, record["seconds"])
