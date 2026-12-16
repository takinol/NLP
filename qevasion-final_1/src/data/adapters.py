"""数据适配器：把不同来源的数据集统一为同一张表。

统一后的字段（所有下游模型只依赖这些列）：
    text_a, text_b, label(int), label_name(str), group(str),
    fine_label(int), fine_label_name(str), president(str), title(str)

数据来源：
- 源任务 QEvasion（ailsntua/QEvasion）：text_a=question, text_b=interview_answer,
  label=clarity_label 归一化后的三分类，fine_label=evasion_label 九分类（仅 train 有标注）；
- 迁移任务 QNLI（nyu-mll/glue, config=qnli）：text_a=question, text_b=sentence, 二分类；
- 迁移任务 LCQMC（C-MTEB/LCQMC）：text_a=sentence1, text_b=sentence2, 二分类；
- 本地文件（WildGuardMix / EZ-STANCE 等）：通过 migration.local 列映射配置接入。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from ..config import LocalMigrationSpec, MigrationConfig, SourceConfig
from ..utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# QEvasion 标签体系
# ---------------------------------------------------------------------------
# 说明：HF 数据集中 clarity 字符串为 "Clear Reply" / "Ambivalent" / "Clear Non-Reply"，
# 论文与实验报告写作 "Ambivalent Reply"；这里统一成报告口径。
_CLARITY_ALIASES = {
    "clear reply": "Clear Reply",
    "clear_reply": "Clear Reply",
    "ambivalent": "Ambivalent Reply",
    "ambivalent reply": "Ambivalent Reply",
    "clear non-reply": "Clear Non-Reply",
    "clear non reply": "Clear Non-Reply",
    "clear nonreply": "Clear Non-Reply",
}

# 细粒度九类（顺序即 fine_label id，与实验报告列出的顺序一致）
EVASION_LABELS: List[str] = [
    "Explicit",
    "Implicit",
    "Dodging",
    "General",
    "Deflection",
    "Partial/half-answer",
    "Declining to answer",
    "Claims ignorance",
    "Clarification",
]
_EVASION_ALIASES = {name.lower(): name for name in EVASION_LABELS}
_EVASION_ALIASES.update(
    {
        "partial / half-answer": "Partial/half-answer",
        "partial half-answer": "Partial/half-answer",
        "claims ignorance": "Claims ignorance",
        "declining to answer": "Declining to answer",
        "claim ignorance": "Claims ignorance",
    }
)


def canonical_clarity(value) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    key = str(value).strip().lower()
    if not key:
        return None
    return _CLARITY_ALIASES.get(key)


def canonical_evasion(value) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    key = str(value).strip().lower()
    if not key:
        return None
    return _EVASION_ALIASES.get(key)


def canonical_label_names(names: List[str]) -> List[str]:
    out = []
    for n in names:
        out.append(canonical_clarity(n) or str(n))
    return out


# ---------------------------------------------------------------------------
# 通用字段标准化
# ---------------------------------------------------------------------------
def _empty_frame(columns: List[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})


def _standardize_qevasion(raw: pd.DataFrame, label_names: List[str]) -> pd.DataFrame:
    raw = raw.copy()
    canon_names = canonical_label_names(label_names)
    name_to_id = {n: i for i, n in enumerate(canon_names)}

    if "question" in raw.columns:
        text_a = raw["question"]
        if "interview_question" in raw.columns:
            text_a = text_a.where(text_a.notna() & (text_a.astype(str).str.strip() != ""), raw["interview_question"])
    else:
        text_a = raw.get("interview_question", pd.Series([""] * len(raw)))

    clarity = raw["clarity_label"].map(canonical_clarity) if "clarity_label" in raw.columns else pd.Series([None] * len(raw))
    evasion = raw["evasion_label"].map(canonical_evasion) if "evasion_label" in raw.columns else pd.Series([None] * len(raw))

    labels = clarity.map(lambda x: name_to_id.get(x, -1) if x is not None else -1).astype(int)
    fine_map = {name: i for i, name in enumerate(EVASION_LABELS)}
    fine_labels = evasion.map(lambda x: fine_map.get(x, -1) if x is not None else -1).astype(int)

    title = raw["title"].fillna("").astype(str).str.strip() if "title" in raw.columns else pd.Series([""] * len(raw))
    president = raw["president"].fillna("").astype(str).str.strip() if "president" in raw.columns else pd.Series([""] * len(raw))
    date = raw["date"].fillna("").astype(str).str.strip() if "date" in raw.columns else pd.Series([""] * len(raw))
    # 访谈级分组：title + date（同名新闻发布会可能对应不同日期/场次）；缺失时退回 title / president
    group = (title + " | " + date).str.strip(" |").str.lower()
    has_title = title != ""
    group = group.where(has_title, president.str.lower())
    group = group.where(group != "", "unknown")

    out = pd.DataFrame(
        {
            "text_a": text_a.fillna("").astype(str),
            "text_b": raw["interview_answer"].fillna("").astype(str) if "interview_answer" in raw.columns else "",
            "label": labels,
            "label_name": [canon_names[i] if 0 <= i < len(canon_names) else "" for i in labels],
            "fine_label": fine_labels,
            "fine_label_name": [EVASION_LABELS[i] if 0 <= i < len(EVASION_LABELS) else "" for i in fine_labels],
            "group": group.astype(str),
            "president": president,
            "title": title,
        }
    )
    return out


def _standardize_migration(
    raw: pd.DataFrame,
    text_a_col: str,
    text_b_col: str,
    label_values: pd.Series,
    label_names: List[str],
    group_values: Optional[pd.Series] = None,
) -> pd.DataFrame:
    labels = pd.to_numeric(label_values, errors="coerce").fillna(-1).astype(int)
    n = len(raw)
    out = pd.DataFrame(
        {
            "text_a": raw[text_a_col].fillna("").astype(str),
            "text_b": raw[text_b_col].fillna("").astype(str),
            "label": labels,
            "label_name": [label_names[i] if 0 <= i < len(label_names) else "" for i in labels],
            "fine_label": -1,
            "fine_label_name": "",
            "group": (group_values.fillna("").astype(str) if group_values is not None else pd.Series([""] * n)),
            "president": "",
            "title": "",
        }
    )
    return out


def load_hf_dataset(name: str, config: Optional[str] = None, cache_dir: Optional[str] = None):
    """导入 datasets 并加载 HF 数据集，失败时给出可操作提示。"""
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise ImportError("需要安装 datasets：pip install 'datasets==2.21.0'") from e
    try:
        if config:
            return load_dataset(name, config, cache_dir=cache_dir)
        return load_dataset(name, cache_dir=cache_dir)
    except Exception as e:
        raise RuntimeError(
            f"加载 HuggingFace 数据集失败: {name} (config={config})。\n"
            "请检查：1) 网络是否可访问 huggingface.co（国内可 export HF_ENDPOINT=https://hf-mirror.com）；"
            "2) 数据集是否需要先在网页接受协议并设置 HF_TOKEN；3) 磁盘缓存目录权限。\n"
            f"原始错误: {type(e).__name__}: {e}"
        ) from e


def _dataset_to_pandas(ds, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """把 datasets.Dataset 转为 DataFrame，尽量只保留所需列以省内存。"""
    if columns is not None:
        try:
            ds = ds.select_columns(columns)
        except Exception:
            keep = [c for c in columns if c in ds.column_names]
            ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
    return ds.to_pandas()


# ---------------------------------------------------------------------------
# QEvasion 加载
# ---------------------------------------------------------------------------
def load_qevasion_raw(
    source_cfg: SourceConfig, cache_dir: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """返回标准化后的 (官方 train, 官方 test) 两张表。"""
    ds = load_hf_dataset(source_cfg.hf_name, source_cfg.hf_config, cache_dir)
    if "train" not in ds or "test" not in ds:
        raise RuntimeError(f"QEvasion 应包含 train/test 划分，实际: {list(ds.keys())}")

    needed = [
        "question",
        "interview_question",
        "interview_answer",
        "clarity_label",
        "evasion_label",
        "title",
        "president",
        "date",
    ]
    train_raw = _dataset_to_pandas(ds["train"], needed)
    test_raw = _dataset_to_pandas(ds["test"], needed)

    train = _standardize_qevasion(train_raw, source_cfg.label_names)
    test = _standardize_qevasion(test_raw, source_cfg.label_names)
    logger.info("QEvasion 原始规模: train=%d, test=%d", len(train), len(test))
    return train, test


# ---------------------------------------------------------------------------
# 迁移数据集加载：QNLI / LCQMC / local
# ---------------------------------------------------------------------------
def load_qnli_raw(cache_dir: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    ds = load_hf_dataset("nyu-mll/glue", "qnli", cache_dir)
    label_names = ["Entailment", "Not Entailment"]  # GLUE qnli: 0=entailment, 1=not_entailment
    cols = ["question", "sentence", "label"]
    train_raw = _dataset_to_pandas(ds["train"], cols)
    # GLUE QNLI 官方 test 无标签（label=-1），以官方 validation 作为有标签测试集
    test_raw = _dataset_to_pandas(ds["validation"], cols)
    train = _standardize_migration(train_raw, "question", "sentence", train_raw["label"], label_names)
    test = _standardize_migration(test_raw, "question", "sentence", test_raw["label"], label_names)
    return train, test, label_names


def load_lcqmc_raw(cache_dir: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    ds = load_hf_dataset("C-MTEB/LCQMC", None, cache_dir)
    label_names = ["Not Duplicate", "Duplicate"]  # score: 0/1
    cols = ["sentence1", "sentence2", "score"]
    train_raw = _dataset_to_pandas(ds["train"], cols)
    test_raw = _dataset_to_pandas(ds["validation"], cols)
    train = _standardize_migration(train_raw, "sentence1", "sentence2", train_raw["score"], label_names)
    test = _standardize_migration(test_raw, "sentence1", "sentence2", test_raw["score"], label_names)
    return train, test, label_names


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"不支持的本地数据格式: {path.suffix}（支持 jsonl/json/csv/parquet）")


def load_local_raw(spec: LocalMigrationSpec) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """按配置列映射读取本地文件（WildGuardMix / EZ-STANCE 等）。

    约定：若提供 split_col，则取值落在 test_split_values 的行作为测试集，其余作为训练池；
    若未提供 split_col，则必须保证标签列存在且全部行视为训练池（此时拒绝，因为迁移需要测试集）。
    """
    if not spec.path:
        raise ValueError("migration.name=local 时必须在 migration.local.path 指定数据文件")
    path = Path(spec.path)
    if not path.exists():
        raise FileNotFoundError(f"本地迁移数据不存在: {path}")
    raw = _read_table(path)
    for col in (spec.text_a_col, spec.text_b_col, spec.label_col):
        if col not in raw.columns:
            raise ValueError(f"本地迁移数据缺少列 {col}，现有列: {list(raw.columns)}")

    label_series = raw[spec.label_col]
    if label_series.dtype == object or str(label_series.dtype).startswith("string"):
        if not spec.label_names:
            raise ValueError("标签为字符串时必须提供 migration.local.label_names（按 id 顺序）")
        mapping = {name: i for i, name in enumerate(spec.label_names)}
        mapped = label_series.astype(str).map(mapping)
        if mapped.isna().any():
            bad = sorted(set(label_series.astype(str)) - set(mapping))
            raise ValueError(f"标签列存在未在 label_names 中声明的取值: {bad[:10]}")
        label_series = mapped.astype(int)
        label_names = list(spec.label_names)
    else:
        label_names = list(spec.label_names) if spec.label_names else [
            f"Class {i}" for i in range(int(label_series.max()) + 1)
        ]

    if not spec.split_col or spec.split_col not in raw.columns:
        raise ValueError(
            "本地迁移数据需要 split_col 以区分 train/test（如 split 列，取值 test/validation/dev 视为测试）"
        )
    split_vals = raw[spec.split_col].astype(str).str.lower()
    test_mask = split_vals.isin([str(v).lower() for v in spec.test_split_values])
    if not test_mask.any():
        raise ValueError(f"split_col={spec.split_col} 未找到 test_split_values={spec.test_split_values} 的行")

    group = raw[spec.group_col] if spec.group_col and spec.group_col in raw.columns else None
    train = _standardize_migration(
        raw.loc[~test_mask].reset_index(drop=True),
        spec.text_a_col,
        spec.text_b_col,
        label_series.loc[~test_mask].reset_index(drop=True),
        label_names,
        group.loc[~test_mask].reset_index(drop=True) if group is not None else None,
    )
    test = _standardize_migration(
        raw.loc[test_mask].reset_index(drop=True),
        spec.text_a_col,
        spec.text_b_col,
        label_series.loc[test_mask].reset_index(drop=True),
        label_names,
        group.loc[test_mask].reset_index(drop=True) if group is not None else None,
    )
    return train, test, label_names


def load_migration_raw(
    migration_cfg: MigrationConfig, cache_dir: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    name = migration_cfg.name
    if name == "qnli":
        return load_qnli_raw(cache_dir)
    if name == "lcqmc":
        return load_lcqmc_raw(cache_dir)
    if name == "local":
        return load_local_raw(migration_cfg.local)
    raise ValueError(f"未知迁移数据集: {name}")
