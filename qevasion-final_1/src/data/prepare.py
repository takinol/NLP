"""数据清洗、防泄漏划分、缓存与统计。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from ..config import Config
from ..utils import ensure_dir, get_logger, save_json
from .adapters import EVASION_LABELS, canonical_label_names, load_migration_raw, load_qevasion_raw

logger = get_logger(__name__)

MIN_TOKEN = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# 清洗与统计
# ---------------------------------------------------------------------------
def _normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .map(lambda s: MIN_TOKEN.sub(" ", s).strip())
    )


def clean_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """文本规范化、剔除空文本/非法标签、样本内部去重。

    注意：去重只在传入的划分内部进行，不跨划分删除，以免破坏官方 test 的完整性；
    跨划分重复会单独记录到泄漏统计中。
    """
    df = df.copy()
    raw_rows = len(df)
    for col in ("text_a", "text_b"):
        if col not in df.columns:
            df[col] = ""
        df[col] = _normalize_text(df[col])

    missing_text = int(((df["text_a"] == "") | (df["text_b"] == "")).sum())
    invalid_label = int((df["label"] < 0).sum())

    before = len(df)
    df = df[(df["text_a"] != "") & (df["text_b"] != "") & (df["label"] >= 0)].copy()
    after_text = len(df)
    df = df.drop_duplicates(subset=["text_a", "text_b"], keep="first").reset_index(drop=True)
    dropped_duplicates = after_text - len(df)

    stats = {
        "raw_rows": int(raw_rows),
        "missing_text_rows": missing_text,
        "invalid_label_rows": invalid_label,
        "dropped_empty_or_invalid": int(before - after_text),
        "dropped_duplicates": int(dropped_duplicates),
        "clean_rows": int(len(df)),
    }
    return df, stats


def _token_count(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.split().str.len().fillna(0)


def split_length_stats(df: pd.DataFrame) -> Dict:
    q_tok, a_tok = _token_count(df["text_a"]), _token_count(df["text_b"])
    return {
        "avg_question_tokens": round(float(q_tok.mean()), 2) if len(df) else 0.0,
        "median_question_tokens": float(q_tok.median()) if len(df) else 0.0,
        "avg_answer_tokens": round(float(a_tok.mean()), 2) if len(df) else 0.0,
        "median_answer_tokens": float(a_tok.median()) if len(df) else 0.0,
        "avg_question_chars": round(float(df["text_a"].str.len().mean()), 2) if len(df) else 0.0,
        "avg_answer_chars": round(float(df["text_b"].str.len().mean()), 2) if len(df) else 0.0,
        "min_question_tokens": int(q_tok.min()) if len(df) else 0,
        "max_question_tokens": int(q_tok.max()) if len(df) else 0,
        "min_answer_tokens": int(a_tok.min()) if len(df) else 0,
        "max_answer_tokens": int(a_tok.max()) if len(df) else 0,
    }


def summarize_split(df: pd.DataFrame, label_names: List[str]) -> Dict:
    counts = df["label"].value_counts().to_dict() if len(df) else {}
    dist = {name: int(counts.get(i, 0)) for i, name in enumerate(label_names)}
    total = sum(dist.values())
    out = {"n": int(len(df)), "label_counts": dist}
    if total:
        out["label_ratio"] = {k: round(v / total, 4) for k, v in dist.items()}
        counts_arr = np.array(list(dist.values()), dtype=float)
        nonzero = counts_arr[counts_arr > 0]
        out["imbalance_ratio_major_to_minor"] = round(float(nonzero.max() / nonzero.min()), 2) if len(nonzero) else 0.0
    out.update(split_length_stats(df))
    return out


# ---------------------------------------------------------------------------
# 抽样与划分
# ---------------------------------------------------------------------------
def stratified_subsample_positions(y: Sequence[int], n: int, seed: int) -> np.ndarray:
    """分层抽样返回行位置下标；n<=0 或 n>=len 时返回全部。"""
    from sklearn.model_selection import train_test_split

    y = np.asarray(y, dtype=int)
    idx = np.arange(len(y))
    if n <= 0 or n >= len(y):
        return idx
    uniq, counts = np.unique(y, return_counts=True)
    if n < len(uniq) or (counts < 2).any():
        rng = np.random.RandomState(seed)
        return np.sort(rng.choice(idx, size=n, replace=False))
    chosen, _ = train_test_split(idx, train_size=n, stratify=y, random_state=seed)
    return np.sort(chosen)


def stratified_subsample(df: pd.DataFrame, label_col: str, n: int, seed: int) -> pd.DataFrame:
    pos = stratified_subsample_positions(df[label_col].to_numpy(), n, seed)
    return df.iloc[pos].reset_index(drop=True)


def _group_val_indices(groups: np.ndarray, y: np.ndarray, val_ratio: float, seed: int) -> Optional[np.ndarray]:
    """按组划分验证集：整组进/出，尽量使验证集规模接近 n*val_ratio。

    使用随机顺序的贪心装箱，而非 StratifiedGroupKFold 的固定 fold——
    后者在存在超大规模组（如某场发布会占近半样本）时会产生极小 fold。
    """
    n = len(groups)
    target = max(1, int(round(n * val_ratio)))
    cap = int(np.ceil(target * 1.15))
    sizes = pd.Series(groups).value_counts().to_dict()
    keys = np.array(list(sizes.keys()))
    rng = np.random.RandomState(seed)
    order = rng.permutation(keys)

    val_groups: set = set()
    cur = 0
    for gname in order:
        if cur >= target * 0.95:
            break
        sz = int(sizes[gname])
        if cur + sz <= cap:
            val_groups.add(gname)
            cur += sz
    if cur < target * 0.8:
        remaining = sorted((gn for gn in keys if gn not in val_groups), key=lambda gn: sizes[gn])
        for gname in remaining:
            if cur >= target * 0.95:
                break
            sz = int(sizes[gname])
            if cur + sz <= int(cap * 1.25):
                val_groups.add(gname)
                cur += sz
    if not val_groups or cur >= n:
        return None
    mask = pd.Series(groups).isin(val_groups).to_numpy()
    if mask.sum() == 0 or mask.sum() == n:
        return None
    if len(np.unique(y[mask])) < 2 or len(np.unique(y[~mask])) < 2:
        return None
    return np.where(mask)[0]


def split_train_val(
    df: pd.DataFrame,
    label_col: str,
    val_ratio: float,
    seed: int,
    group_col: str = "group",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """划分 train/val。

    若 group_col 具有重复分组（如同一场访谈 title），使用 StratifiedGroupKFold
    保证同一组不跨 train/val（防来源泄漏）；否则使用分层随机划分。
    """
    df = df.reset_index(drop=True)
    n = len(df)
    if val_ratio <= 0 or n < 2:
        return df, df.iloc[0:0].copy()

    y = df[label_col].to_numpy()
    groups = None
    if group_col in df.columns:
        g = df[group_col].fillna("").astype(str)
        if 1 < g.nunique() < n:
            groups = g.to_numpy()

    if groups is not None:
        idx = _group_val_indices(groups, y, val_ratio, seed)
        if idx is not None and len(idx) < n:
            va_mask = np.zeros(n, dtype=bool)
            va_mask[idx] = True
            return (
                df.loc[~va_mask].reset_index(drop=True),
                df.loc[va_mask].reset_index(drop=True),
            )
        logger.warning("分组划分未能满足约束，退回分层随机划分")

    try:
        n_val = max(1, min(n - 1, int(round(n * val_ratio))))
        sss = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed)
        tr_idx, va_idx = next(sss.split(df, y))
    except Exception:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n)
        n_val = max(1, min(n - 1, int(round(n * val_ratio))))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
    return (
        df.iloc[np.sort(tr_idx)].reset_index(drop=True),
        df.iloc[np.sort(va_idx)].reset_index(drop=True),
    )


def assign_ids(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    df.insert(0, "id", [f"{prefix}_{i:05d}" for i in range(len(df))])
    return df


# ---------------------------------------------------------------------------
# 构建源任务 / 迁移任务
# ---------------------------------------------------------------------------
def _leakage_stats(train_clean: pd.DataFrame, test_clean: pd.DataFrame) -> Dict:
    train_groups = set(train_clean["group"].astype(str)) - {"", "unknown"}
    test_groups = set(test_clean["group"].astype(str)) - {"", "unknown"}
    overlap = sorted(train_groups & test_groups)
    leak_mask = test_clean["group"].astype(str).isin(overlap)
    merged = train_clean[["text_a", "text_b"]].merge(
        test_clean[["text_a", "text_b"]], on=["text_a", "text_b"], how="inner"
    )
    return {
        "n_train_groups": len(train_groups),
        "n_test_groups": len(test_groups),
        "n_overlapping_groups": len(overlap),
        "test_samples_in_overlapping_groups": int(leak_mask.sum()),
        "test_ratio_in_overlapping_groups": round(float(leak_mask.mean()), 4) if len(test_clean) else 0.0,
        "exact_duplicate_pairs_across_train_test": int(len(merged)),
        "overlap_examples": overlap[:10],
    }


def build_source_frames(cfg: Config) -> Tuple[Dict[str, pd.DataFrame], Dict]:
    label_names = canonical_label_names(cfg.source.label_names)
    train_raw, test_raw = load_qevasion_raw(cfg.source, cfg.cache_dir)
    train_clean, st_train = clean_frame(train_raw)
    test_clean, st_test = clean_frame(test_raw)
    _check_labels(train_clean, len(label_names), "QEvasion train")
    _check_labels(test_clean, len(label_names), "QEvasion test")

    leak = _leakage_stats(train_clean, test_clean)
    if leak["test_samples_in_overlapping_groups"]:
        logger.warning(
            "QEvasion 官方 train/test 存在来源重叠：%d/%d 条测试样本所在访谈也出现在 train（%.1f%%）",
            leak["test_samples_in_overlapping_groups"],
            len(test_clean),
            100 * leak["test_ratio_in_overlapping_groups"],
        )

    train_split, val_split = split_train_val(
        train_clean, "label", cfg.source.val_ratio, cfg.seed, group_col="group"
    )
    frames = {
        "train": assign_ids(train_split, "qev_train"),
        "val": assign_ids(val_split, "qev_val"),
        "test": assign_ids(test_clean, "qev_test"),
    }
    stats = {
        "label_names": label_names,
        "fine_label_names": list(EVASION_LABELS),
        "cleaning": {"train": st_train, "test": st_test},
        "leakage": leak,
        "splits": {k: summarize_split(v, label_names) for k, v in frames.items()},
    }
    return frames, stats


def build_migration_frames(cfg: Config) -> Tuple[Dict[str, pd.DataFrame], Dict]:
    raw_train, raw_test, label_names = load_migration_raw(cfg.migration, cfg.cache_dir)
    train_clean, st_train = clean_frame(raw_train)
    test_clean, st_test = clean_frame(raw_test)
    _check_labels(train_clean, len(label_names), f"{cfg.migration.name} train")
    _check_labels(test_clean, len(label_names), f"{cfg.migration.name} test")

    if cfg.migration.max_train and len(train_clean) > cfg.migration.max_train:
        full_train_n = len(train_clean)
        train_clean = stratified_subsample(train_clean, "label", cfg.migration.max_train, cfg.seed)
    else:
        full_train_n = len(train_clean)

    if cfg.migration.max_test and len(test_clean) > cfg.migration.max_test:
        full_test_n = len(test_clean)
        test_clean = stratified_subsample(test_clean, "label", cfg.migration.max_test, cfg.seed)
    else:
        full_test_n = len(test_clean)

    leak = _leakage_stats(train_clean, test_clean)
    train_split, val_split = split_train_val(
        train_clean, "label", cfg.migration.val_ratio, cfg.seed, group_col="group"
    )
    name = cfg.migration.name
    frames = {
        "train": assign_ids(train_split, f"{name}_train"),
        "val": assign_ids(val_split, f"{name}_val"),
        "test": assign_ids(test_clean, f"{name}_test"),
    }
    stats = {
        "name": name,
        "label_names": list(label_names),
        "cleaning": {"train": st_train, "test": st_test},
        "leakage": leak,
        "sampling": {
            "full_clean_train_pool": int(full_train_n),
            "used_train_pool": int(len(train_clean)),
            "full_clean_test": int(full_test_n),
            "used_test": int(len(test_clean)),
            "max_train": int(cfg.migration.max_train),
            "max_test": int(cfg.migration.max_test),
        },
        "splits": {k: summarize_split(v, label_names) for k, v in frames.items()},
    }
    return frames, stats


def _check_labels(df: pd.DataFrame, n_classes: int, where: str) -> None:
    if not len(df):
        raise ValueError(f"{where}: 清洗后无有效样本")
    bad = df.loc[~df["label"].between(0, n_classes - 1), "label"]
    if len(bad):
        raise ValueError(f"{where}: 存在越界标签 {sorted(bad.unique().tolist())}，期望 [0,{n_classes - 1}]")


# ---------------------------------------------------------------------------
# 落盘 / 读取
# ---------------------------------------------------------------------------
def signature(cfg: Config) -> Dict:
    return {
        "seed": cfg.seed,
        "source": {
            "hf_name": cfg.source.hf_name,
            "hf_config": cfg.source.hf_config,
            "val_ratio": cfg.source.val_ratio,
            "label_names": canonical_label_names(cfg.source.label_names),
        },
        "migration": {
            "name": cfg.migration.name,
            "max_train": cfg.migration.max_train,
            "max_test": cfg.migration.max_test,
            "val_ratio": cfg.migration.val_ratio,
            "local_path": cfg.migration.local.path if cfg.migration.name == "local" else "",
            "local_cols": {
                "text_a": cfg.migration.local.text_a_col,
                "text_b": cfg.migration.local.text_b_col,
                "label": cfg.migration.local.label_col,
                "split": cfg.migration.local.split_col,
            }
            if cfg.migration.name == "local"
            else None,
        },
    }


def prepare_all(cfg: Config) -> Dict:
    """读取远程数据 -> 清洗 -> 划分 -> 保存 parquet 与统计。"""
    processed = ensure_dir(cfg.processed_dir)
    logger.info("准备源数据集 QEvasion ...")
    src_frames, src_stats = build_source_frames(cfg)
    logger.info("准备迁移数据集 %s ...", cfg.migration.name)
    mig_frames, mig_stats = build_migration_frames(cfg)

    for split, df in src_frames.items():
        df.to_parquet(processed / f"source_{split}.parquet", index=False)
    mig_name = cfg.migration.name
    for split, df in mig_frames.items():
        df.to_parquet(processed / f"{mig_name}_{split}.parquet", index=False)

    meta = {
        "signature": signature(cfg),
        "source": {
            "key": "source",
            "label_names": src_stats["label_names"],
            "fine_label_names": list(EVASION_LABELS),
        },
        "migration": {"key": mig_name, "label_names": mig_stats["label_names"]},
        "stats": {"source": src_stats, "migration": mig_stats},
    }
    save_json(meta, processed / "meta.json")
    return meta


def ensure_processed(cfg: Config) -> Dict:
    """返回 {"source": {train,val,test}, "migration": {...}, "meta": {...}}；缓存失效时自动重建。"""
    processed = cfg.processed_dir
    meta_path = processed / "meta.json"
    mig_name = cfg.migration.name
    expected = [processed / f"source_{s}.parquet" for s in ("train", "val", "test")] + [
        processed / f"{mig_name}_{s}.parquet" for s in ("train", "val", "test")
    ]
    meta = None
    if meta_path.exists() and all(p.exists() for p in expected):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("signature") != signature(cfg):
            logger.info("配置或随机种子变化，重新构建处理后数据 ...")
            meta = None
    if meta is None:
        meta = prepare_all(cfg)

    out = {"meta": meta}
    for key, prefix in (("source", "source"), ("migration", mig_name)):
        out[key] = {
            split: pd.read_parquet(processed / f"{prefix}_{split}.parquet")
            for split in ("train", "val", "test")
        }
    return out
