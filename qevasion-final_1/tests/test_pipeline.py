"""合成数据单元测试：不依赖网络与 GPU，验证核心逻辑正确性。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import select_error_samples
from src.config import LocalMigrationSpec, TFIDFConfig, load_config
from src.data.adapters import (
    EVASION_LABELS,
    _standardize_qevasion,
    canonical_clarity,
    canonical_evasion,
    load_local_raw,
)
from src.data.prepare import (
    clean_frame,
    split_train_val,
    stratified_subsample_positions,
)
from src.experiment import remap_probs
from src.extensions import analyze_hierarchy
from src.metrics import build_predictions_df, compute_metrics, majority_baseline
from src.models.tfidf import TfidfLogReg

LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_compute_metrics_matches_sklearn():
    from sklearn.metrics import accuracy_score, f1_score

    y_true = [0, 0, 1, 1, 2, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0, 2]
    m = compute_metrics(y_true, y_pred, LABELS)
    assert m["n"] == 7
    assert m["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert m["macro_f1"] == pytest.approx(f1_score(y_true, y_pred, average="macro"))
    assert len(m["confusion_matrix"]["matrix"]) == 3
    assert sum(sum(r) for r in m["confusion_matrix"]["matrix"]) == 7
    assert m["per_class"]["Clear Reply"]["support"] == 2


def test_majority_baseline():
    pred, probs = majority_baseline([0, 2, 2, 1], n_test=3, label_names=LABELS)
    assert pred.tolist() == [2, 2, 2]
    assert probs.shape == (3, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_build_predictions_df_columns():
    frame = pd.DataFrame(
        {
            "id": ["a", "b"],
            "text_a": ["q1", "q2"],
            "text_b": ["a1", "a2"],
            "group": ["g", "h"],
            "label": [0, 2],
        }
    )
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]], dtype=np.float32)
    df = build_predictions_df(frame, probs, LABELS, "tfidf")
    for col in ("gold_label", "pred_label", "confidence", "correct", "prob_Clear_Reply", "prob_Clear_Non_Reply"):
        assert col in df.columns
    assert df["correct"].tolist() == [True, True]
    assert df["confidence"].tolist() == pytest.approx([0.7, 0.7])


def test_remap_probs():
    src = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]], dtype=np.float32)
    out = remap_probs(src, {0: 0, 1: 1, 2: 1}, n_target_classes=2)
    assert out.shape == (2, 2)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert out[0, 0] == pytest.approx(0.5) and out[0, 1] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        remap_probs(src, {0: 0}, n_target_classes=2)


# ---------------------------------------------------------------------------
# adapters / cleaning / splitting
# ---------------------------------------------------------------------------
def test_label_canonicalization():
    assert canonical_clarity("Ambivalent") == "Ambivalent Reply"
    assert canonical_clarity("clear non-reply") == "Clear Non-Reply"
    assert canonical_clarity("???") is None
    assert canonical_evasion("partial/half-answer") == "Partial/half-answer"
    assert canonical_evasion("") is None
    assert len(EVASION_LABELS) == 9


def test_standardize_qevasion():
    raw = pd.DataFrame(
        {
            "question": ["q1", "q2", ""],
            "interview_question": ["full q1", "full q2", "full q3"],
            "interview_answer": ["a1", "a2", "a3"],
            "clarity_label": ["Ambivalent", "Clear Reply", "Unknown Label"],
            "evasion_label": ["Implicit", "Explicit", ""],
            "title": ["Interview A", "", "Interview C"],
            "president": ["Biden", "Trump", "Obama"],
        }
    )
    out = _standardize_qevasion(raw, LABELS)
    assert out["label"].tolist() == [1, 0, -1]
    assert out["fine_label"].tolist()[0] == EVASION_LABELS.index("Implicit")
    assert out["fine_label"].tolist()[1] == EVASION_LABELS.index("Explicit")
    assert out["fine_label"].tolist()[2] == -1
    # question 为空时回退到 interview_question
    assert out["text_a"].tolist()[2] == "full q3"
    # 分组：title 优先，空则退回 president
    assert out["group"].tolist()[:2] == ["interview a", "trump"]


def test_load_local_raw(tmp_path):
    import json

    p = tmp_path / "local.jsonl"
    rows = [
        {"a": "q1", "b": "ans1", "lab": "refusal", "split": "train"},
        {"a": "q2", "b": "ans2", "lab": "compliance", "split": "train"},
        {"a": "q3", "b": "ans3", "lab": "refusal", "split": "test"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    spec = LocalMigrationSpec(
        path=str(p), text_a_col="a", text_b_col="b", label_col="lab", split_col="split",
        test_split_values=["test"], label_names=["compliance", "refusal"],
    )
    tr, te, names = load_local_raw(spec)
    assert names == ["compliance", "refusal"]
    assert len(tr) == 2 and len(te) == 1
    assert tr["label"].tolist() == [1, 0]
    assert te["text_a"].tolist() == ["q3"]


def test_clean_frame():
    df = pd.DataFrame(
        {
            "text_a": ["q1", "q1", "  ", "q2", "q3"],
            "text_b": ["a1  with   spaces", "a1 with spaces", "a", "a2", "a3"],
            "label": [0, 0, 1, 2, -1],
        }
    )
    cleaned, stats = clean_frame(df)
    assert len(cleaned) == 2
    assert stats["raw_rows"] == 5
    assert stats["missing_text_rows"] == 1
    assert stats["invalid_label_rows"] == 1
    assert stats["dropped_duplicates"] == 1
    assert cleaned["text_b"].tolist()[0] == "a1 with spaces"


def test_split_train_val_group_disjoint():
    rows = []
    for g in range(20):
        for c in range(3):
            for k in range(2):
                rows.append({"text_a": f"{g}-{c}-{k}", "text_b": "x", "label": c, "group": f"title_{g}"})
    df = pd.DataFrame(rows)
    tr, va = split_train_val(df, "label", val_ratio=0.2, seed=42, group_col="group")
    assert len(tr) + len(va) == len(df)
    assert len(va) > 0
    assert set(tr["group"]).isdisjoint(set(va["group"]))
    tr2, va2 = split_train_val(df, "label", val_ratio=0.2, seed=42, group_col="group")
    assert tr["text_a"].tolist() == tr2["text_a"].tolist()
    assert va["text_a"].tolist() == va2["text_a"].tolist()


def test_split_group_with_giant_group():
    """存在超大规模组（占 60%）时，验证集不能包含它且规模应接近目标。"""
    rows = []
    for g, size in (("giant", 120), ("g1", 20), ("g2", 20), ("g3", 20), ("g4", 20)):
        for i in range(size):
            rows.append({"text_a": f"{g}-{i}", "text_b": "x", "label": i % 3, "group": g})
    df = pd.DataFrame(rows)
    tr, va = split_train_val(df, "label", val_ratio=0.15, seed=1, group_col="group")
    assert "giant" not in set(va["group"])
    assert set(tr["group"]).isdisjoint(set(va["group"]))
    assert 0.7 * 0.15 * len(df) <= len(va) <= 1.4 * 0.15 * len(df)
    assert len(tr) + len(va) == len(df)


def test_split_fallback_without_groups():
    df = pd.DataFrame({"text_a": [f"q{i}" for i in range(30)], "text_b": "x", "label": [i % 3 for i in range(30)], "group": ""})
    tr, va = split_train_val(df, "label", val_ratio=0.2, seed=7, group_col="group")
    assert len(va) == 6 and len(tr) == 24
    assert set(va["label"]) == {0, 1, 2}


def test_stratified_subsample_positions():
    y = np.array([0] * 60 + [1] * 30 + [2] * 10)
    pos = stratified_subsample_positions(y, 20, seed=0)
    assert len(pos) == 20
    counts = pd.Series(y[pos]).value_counts().to_dict()
    assert counts.get(0) == 12 and counts.get(1) == 6 and counts.get(2) == 2
    assert stratified_subsample_positions(y, 0, seed=0).tolist() == list(range(100))


# ---------------------------------------------------------------------------
# TF-IDF + LR
# ---------------------------------------------------------------------------
def _make_text_dataset(n_per_class: int = 30, seed: int = 0):
    rng = np.random.RandomState(seed)
    rows = []
    keywords = {
        0: ["yes", "indeed", "absolutely", "answer", "policy"],
        1: ["maybe", "partly", "however", "consider", "says"],
        2: ["no", "refuse", "cannot", "decline", "comment"],
    }
    for c in range(3):
        for i in range(n_per_class):
            a = " ".join(rng.choice(keywords[c], size=4)) + f" filler{i % 3}"
            rows.append({"text_a": f"question about topic {i % 5}", "text_b": a, "label": c})
    return pd.DataFrame(rows)


def test_tfidf_fit_predict_save_load(tmp_path):
    df = _make_text_dataset()
    tr, va = split_train_val(df, "label", 0.2, 42, group_col="none")
    cfg = TFIDFConfig()
    model = TfidfLogReg(cfg, seed=42)
    model.fit(tr, "label", valid_df=va, label_names=LABELS)
    probs = model.predict_proba(va)
    assert probs.shape == (len(va), 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    m = compute_metrics(va["label"].to_numpy(), probs.argmax(1), LABELS)
    assert m["macro_f1"] >= 0.9

    model.save(tmp_path / "m")
    loaded = TfidfLogReg.load(tmp_path / "m")
    assert np.allclose(loaded.predict_proba(va), probs)


# ---------------------------------------------------------------------------
# label hierarchy
# ---------------------------------------------------------------------------
def test_analyze_hierarchy_deterministic_tree():
    mapping = {0: [0], 1: [1, 2, 3, 4], 2: [5, 6, 7]}
    rows = []
    for coarse, fines in mapping.items():
        for f in fines:
            for _ in range(5):
                rows.append({"label": coarse, "fine_label": f})
    df = pd.DataFrame(rows)
    ct, stats = analyze_hierarchy(df, LABELS, EVASION_LABELS)
    assert stats["consistency_rate"] == 1.0
    assert stats["n_violations"] == 0
    assert stats["mapping_fine_id_to_coarse_id"]["0"] == 0
    assert stats["mapping_fine_id_to_coarse_id"]["5"] == 2
    assert ct.shape == (3, 9)

    bad = df.copy()
    bad.loc[0, "label"] = 2  # 注入一条不一致
    _, stats2 = analyze_hierarchy(bad, LABELS, EVASION_LABELS)
    assert stats2["consistency_rate"] < 1.0
    assert stats2["n_violations"] == 1


# ---------------------------------------------------------------------------
# error analysis
# ---------------------------------------------------------------------------
def test_select_error_samples_diversity():
    n = 20
    frame = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n)],
            "text_a": [f"question {i}?" for i in range(n)],
            "text_b": [("answer " * (i % 7 + 1)) for i in range(n)],
            "group": "g",
            "label": [i % 3 for i in range(n)],
        }
    )
    probs = np.full((n, 3), 0.1, dtype=np.float32)
    probs[np.arange(n), np.array([i % 3 for i in range(n)])] = 0.8
    pred_df = build_predictions_df(frame, probs, LABELS, "tfidf")
    # 制造一部分错误
    wrong_idx = [0, 3, 6, 9, 12, 15]
    for i in wrong_idx:
        pred_df.loc[i, "correct"] = False
        pred_df.loc[i, "pred_label"] = (pred_df.loc[i, "gold_label"] + 1) % 3
        pred_df.loc[i, "pred_name"] = LABELS[pred_df.loc[i, "pred_label"]]
        pred_df.loc[i, "confidence"] = 0.6 + 0.05 * (i % 4)
    samples = select_error_samples(pred_df, n=5)
    assert len(samples) == 5
    assert samples["id"].is_unique
    assert samples["heuristic_tags"].map(len).min() > 0
    assert "question_excerpt" in samples.columns


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def test_load_default_config():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    assert cfg.migration.name == "qnli"
    assert cfg.migration.direct_label_map == {0: 0, 1: 1, 2: 1}
    assert len(cfg.source.label_names) == 3
    assert Path(cfg.paths.output_dir).is_absolute()
    assert cfg.transformer.precision == "auto"
