"""误判样本筛选与案例分析报告生成（供论文“五个误判样本”小节使用）。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .utils import ensure_dir, get_logger, load_json

logger = get_logger(__name__)


def _excerpt(text, max_chars: int) -> str:
    s = re.sub(r"\s+", " ", "" if text is None else str(text)).strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + "…"


def _md_escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def select_error_samples(pred_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """挑选多样化且信息量高的误判样本。

    策略：先按 (gold→pred) 错误方向分组，每个方向内部按置信度从高到低，
    再轮询各方向取样本，保证覆盖不同误判类型；并附带启发式错误标签。
    """
    df = pred_df.copy()
    if "correct" not in df.columns:
        df["correct"] = df["gold_label"].astype(int) == df["pred_label"].astype(int)
    df["answer_words"] = df["text_b"].fillna("").astype(str).str.split().str.len()

    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    if prob_cols:
        probs = df[prob_cols].to_numpy(dtype=float)
        if probs.shape[1] >= 2:
            part = np.sort(probs, axis=1)
            df["margin"] = part[:, -1] - part[:, -2]
        else:
            df["margin"] = 1.0
    else:
        df["margin"] = 1.0

    q90 = float(df["answer_words"].quantile(0.90)) if len(df) else 0.0
    q10 = float(df["answer_words"].quantile(0.10)) if len(df) else 0.0

    errors = df.loc[~df["correct"].astype(bool)].copy()
    if errors.empty:
        return errors.iloc[0:0].copy()

    errors["pair"] = errors["gold_name"].astype(str) + " → " + errors["pred_name"].astype(str)
    groups: List[pd.DataFrame] = []
    for _, g in errors.groupby("pair", sort=False):
        groups.append(g.sort_values("confidence", ascending=False).reset_index(drop=True))
    groups.sort(key=lambda g: (-len(g), -float(g["confidence"].iloc[0])))

    picked: List[pd.Series] = []
    ptrs = [0] * len(groups)
    while len(picked) < n:
        progressed = False
        for gi, g in enumerate(groups):
            if len(picked) >= n:
                break
            if ptrs[gi] < len(g):
                picked.append(g.iloc[ptrs[gi]])
                ptrs[gi] += 1
                progressed = True
        if not progressed:
            break
    out = pd.DataFrame(picked).reset_index(drop=True)

    tags = []
    for _, r in out.iterrows():
        t = []
        if r["answer_words"] > q90:
            t.append(f"长回答(>{int(round(q90))}词)")
        if r["answer_words"] < q10:
            t.append(f"短回答(<{int(round(q10))}词)")
        if float(r["margin"]) < 0.10:
            t.append("类别概率接近(标签边界模糊)")
        if float(r["confidence"]) >= 0.85:
            t.append("高置信误判(疑似标注噪声或边界歧义)")
        if not t:
            t.append("中等置信误判(需人工语义复核)")
        tags.append("；".join(t))
    out["heuristic_tags"] = tags
    out["question_excerpt"] = out["text_a"].map(lambda s: _excerpt(s, 160))
    out["answer_excerpt"] = out["text_b"].map(lambda s: _excerpt(s, 320))
    return out


def write_error_report(
    samples: pd.DataFrame,
    pred_df: pd.DataFrame,
    task_desc: str,
    model_name: str,
    md_path: str | Path,
    csv_path: str | Path,
) -> Tuple[int, int]:
    md_path, csv_path = Path(md_path), Path(csv_path)
    ensure_dir(md_path.parent)
    n_total = len(pred_df)
    n_err = int((~pred_df["correct"].astype(bool)).sum())

    export = pd.DataFrame()
    if len(samples):
        export["rank"] = range(1, len(samples) + 1)
        for col in ("id", "gold_name", "pred_name", "gold_label", "pred_label", "confidence", "margin",
                    "answer_words", "heuristic_tags", "question_excerpt", "answer_excerpt", "group",
                    "text_a", "text_b"):
            export[col] = samples[col].to_numpy() if col in samples.columns else ""
        export.to_csv(csv_path, index=False, encoding="utf-8-sig")

    lines: List[str] = []
    lines.append(f"## 误判案例分析 · {task_desc} · 模型 `{model_name}`")
    lines.append("")
    lines.append(f"- 样本总数：{n_total}；错误样本：{n_err}（错误率 {n_err / max(1, n_total):.2%}）；以下展示 {len(samples)} 条典型误判。")
    lines.append("- 启发式标签仅用于辅助归类，论文中需结合原文语义说明具体原因（长而空泛/部分回答/隐式回答/主题转移/明确拒答/标签边界模糊/数据噪声）。")
    lines.append("")
    lines.append("### 误判方向分布（Top 5）")
    lines.append("")
    lines.append("| 真实 → 预测 | 数量 | 占错误比例 |")
    lines.append("|---|---|---|")
    err_df = pred_df.loc[~pred_df["correct"].astype(bool)]
    if len(err_df):
        pair_counts = (err_df["gold_name"].astype(str) + " → " + err_df["pred_name"].astype(str)).value_counts().head(5)
        for pair, cnt in pair_counts.items():
            lines.append(f"| {_md_escape(pair)} | {int(cnt)} | {cnt / max(1, n_err):.1%} |")
    else:
        lines.append("| （无错误） | 0 | - |")
    lines.append("")
    lines.append("### 典型误判样本")
    lines.append("")
    lines.append("| # | ID | 真实标签 | 预测标签 | 置信度 | 回答词数 | 问题（截断，≤160 字符） | 回答（截断，≤320 字符） | 启发式提示 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for i, (_, r) in enumerate(samples.iterrows(), start=1):
        lines.append(
            f"| {i} | {_md_escape(r['id'])} | {_md_escape(r['gold_name'])} | {_md_escape(r['pred_name'])} | "
            f"{float(r['confidence']):.3f} | {int(r['answer_words'])} | {_md_escape(r['question_excerpt'])} | "
            f"{_md_escape(r['answer_excerpt'])} | {_md_escape(r['heuristic_tags'])} |"
        )
    lines.append("")
    lines.append("> 完整文本见同名 CSV；如需查看某条样本全文，可在 `predictions_test.csv` 中按 `id` 检索。")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_total, n_err


def _best_model_dir(root: Path) -> Optional[Tuple[str, Path, Dict]]:
    best = None
    if not root.exists():
        return None
    for d in sorted(root.iterdir()):
        mpath = d / "metrics.json"
        if not d.is_dir() or not mpath.exists() or d.name == "majority":
            continue
        m = load_json(mpath)
        if best is None or float(m.get("macro_f1", -1)) > float(best[2].get("macro_f1", -1)):
            best = (d.name, d, m)
    return best


def run_error_analysis(
    output_dir: str | Path,
    task: str = "all",
    model: Optional[str] = None,
    n: int = 5,
) -> List[Path]:
    output_dir = Path(output_dir)
    out_dir = ensure_dir(output_dir / "error_analysis")
    tasks = []
    if task in ("source", "all"):
        tasks.append(("source", output_dir / "source", "源任务 QEvasion 测试集"))
    if task in ("transfer", "all"):
        tasks.append(("transfer", output_dir / "transfer" / "adapted", "迁移任务适配训练模型测试集"))
    written: List[Path] = []
    for key, root, desc in tasks:
        if model:
            cand = root / model
            if not (cand / "metrics.json").exists():
                logger.warning("未找到 %s，跳过 %s 误判分析", cand, key)
                continue
            m = load_json(cand / "metrics.json")
            best = (model, cand, m)
        else:
            best = _best_model_dir(root)
        if best is None:
            logger.warning("未找到可用的 predictions（%s），跳过 %s 误判分析；请先运行 run_main.py", root, key)
            continue
        mname, mdir, metrics = best
        pred_path = mdir / "predictions_test.csv"
        if not pred_path.exists():
            logger.warning("缺少预测明细文件 %s，跳过", pred_path)
            continue
        pred_df = pd.read_csv(pred_path)
        samples = select_error_samples(pred_df, n=n)
        md_path = out_dir / f"{key}_{mname}.md"
        csv_path = out_dir / f"{key}_{mname}.csv"
        n_total, n_err = write_error_report(samples, pred_df, desc, mname, md_path, csv_path)
        logger.info("误判分析已写入 %s（%d/%d 错误）", md_path, n_err, n_total)
        written.extend([md_path, csv_path])
    return written
