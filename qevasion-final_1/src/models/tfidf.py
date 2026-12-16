"""基线 A：TF-IDF + Logistic Regression。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from ..config import TFIDFConfig
from ..metrics import expand_proba
from ..utils import ensure_dir, get_logger, save_json

logger = get_logger(__name__)


class TfidfLogReg:
    """词袋 TF-IDF + 逻辑回归。

    - 文本对以空格拼接（question + answer / premise + hypothesis）；
    - tune_on_val=True 时在验证集上比较 n-gram、class_weight、C 的小网格，选 Macro-F1 最优组合；
    - 保存 vectorizer 与分类器，可直接用于迁移数据的“直接迁移”评估。
    """

    def __init__(self, cfg: TFIDFConfig, seed: int = 42):
        self.cfg = cfg
        self.seed = seed
        self.vectorizer_: Optional[TfidfVectorizer] = None
        self.clf_: Optional[LogisticRegression] = None
        self.label_names_: List[str] = []
        self.n_classes_: int = 0
        self.best_params_: Dict = {}
        self.tuning_: List[Dict] = []

    # ------------------------------------------------------------------
    @staticmethod
    def join_texts(df: pd.DataFrame) -> List[str]:
        return (df["text_a"].fillna("").astype(str) + " " + df["text_b"].fillna("").astype(str)).tolist()

    def _build_vectorizer(self, ngram_range: Tuple[int, int]) -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=tuple(ngram_range),
            min_df=self.cfg.min_df,
            max_features=self.cfg.max_features,
            sublinear_tf=self.cfg.sublinear_tf,
            strip_accents=self.cfg.strip_accents,
            lowercase=True,
            token_pattern=r"(?u)\b\w\w+\b",
        )

    def _candidates(self) -> List[Tuple[Tuple[int, int], Optional[str], float]]:
        if self.cfg.tune_on_val:
            return [
                (tuple(ng), cw, float(C))
                for ng in self.cfg.ngram_ranges
                for cw in self.cfg.class_weights
                for C in self.cfg.Cs
            ]
        f = self.cfg.fixed
        return [(tuple(f.ngram_range), f.class_weight, float(f.C))]

    @staticmethod
    def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
        return float(
            f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)
        )

    # ------------------------------------------------------------------
    def fit(
        self,
        train_df: pd.DataFrame,
        label_col: str = "label",
        valid_df: Optional[pd.DataFrame] = None,
        label_names: Optional[Sequence[str]] = None,
    ) -> "TfidfLogReg":
        y_train = train_df[label_col].astype(int).to_numpy()
        if label_names is None:
            label_names = [str(i) for i in range(int(y_train.max()) + 1)]
        self.label_names_ = list(label_names)
        self.n_classes_ = len(self.label_names_)
        if valid_df is not None:
            if label_col not in valid_df.columns:
                raise ValueError(f"valid_df 缺少标签列 {label_col}")
            y_val = valid_df[label_col].astype(int).to_numpy()
        else:
            y_val = None

        texts_train = self.join_texts(train_df)
        texts_val = self.join_texts(valid_df) if valid_df is not None else None

        best = None
        self.tuning_ = []
        for ng, cw, C in self._candidates():
            t0 = time.perf_counter()
            vec = self._build_vectorizer(ng)
            X_tr = vec.fit_transform(texts_train)
            clf = LogisticRegression(
                C=C,
                class_weight=cw,
                solver="liblinear",
                dual=True,
                max_iter=self.cfg.max_iter,
                random_state=self.seed,
            )
            clf.fit(X_tr, y_train)
            elapsed = time.perf_counter() - t0
            record = {
                "ngram_range": list(ng),
                "class_weight": cw,
                "C": C,
                "n_features": int(X_tr.shape[1]),
                "train_seconds": round(elapsed, 3),
                "val_macro_f1": None,
            }
            if texts_val is not None and y_val is not None and len(y_val):
                probs_val = expand_proba(clf.predict_proba(vec.transform(texts_val)), clf.classes_, self.n_classes_)
                score = self._macro_f1(y_val, probs_val.argmax(1), self.n_classes_)
                record["val_macro_f1"] = round(score, 4)
            self.tuning_.append(record)
            # 无验证集时按候选顺序取第一个（即 fixed）
            is_better = best is None or (
                record["val_macro_f1"] is not None
                and (best[0] is None or record["val_macro_f1"] > best[0])
            )
            if is_better:
                best = (record["val_macro_f1"], vec, clf, record)

        assert best is not None
        _, self.vectorizer_, self.clf_, best_record = best
        self.best_params_ = {
            "ngram_range": best_record["ngram_range"],
            "class_weight": best_record["class_weight"],
            "C": best_record["C"],
            "n_features": best_record["n_features"],
        }
        logger.info(
            "TF-IDF+LR 训练完成: best=%s (val_macro_f1=%s)",
            self.best_params_,
            best_record["val_macro_f1"],
        )
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.vectorizer_ is None or self.clf_ is None:
            raise RuntimeError("模型尚未训练或加载")
        X = self.vectorizer_.transform(self.join_texts(df))
        return expand_proba(self.clf_.predict_proba(X), self.clf_.classes_, self.n_classes_)

    # ------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        directory = ensure_dir(directory)
        joblib.dump(
            {
                "vectorizer": self.vectorizer_,
                "clf": self.clf_,
                "label_names": self.label_names_,
                "n_classes": self.n_classes_,
                "best_params": self.best_params_,
                "tuning": self.tuning_,
            },
            directory / "model.joblib",
        )
        save_json(
            {"best_params": self.best_params_, "tuning": self.tuning_, "label_names": self.label_names_},
            directory / "model_meta.json",
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "TfidfLogReg":
        directory = Path(directory)
        obj = cls.__new__(cls)
        state = joblib.load(directory / "model.joblib")
        obj.cfg = None  # type: ignore[assignment]
        obj.seed = 42
        obj.vectorizer_ = state["vectorizer"]
        obj.clf_ = state["clf"]
        obj.label_names_ = state["label_names"]
        obj.n_classes_ = state["n_classes"]
        obj.best_params_ = state["best_params"]
        obj.tuning_ = state.get("tuning", [])
        return obj
