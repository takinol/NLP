"""基线 B-1：预训练句子表示（Sentence-Transformer）+ 逻辑回归。

特征构造：
    emb_a = ST(text_a), emb_b = ST(text_b)  （L2 归一化）
    concat_diff: [emb_a ; emb_b ; |emb_a - emb_b|]
用同一编码器对两段文本分别编码，不微调编码器，只在下游训练线性分类器。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from ..config import EmbeddingConfig
from ..metrics import expand_proba
from ..utils import ensure_dir, get_logger, save_json

logger = get_logger(__name__)


class EmbeddingFeatureExtractor:
    def __init__(self, cfg: EmbeddingConfig, device=None, cache_dir: Optional[str] = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "需要安装 sentence-transformers：pip install 'sentence-transformers==3.1.1'"
            ) from e
        self.cfg = cfg
        kwargs = {}
        if device is not None:
            kwargs["device"] = str(device)
        if cache_dir:
            kwargs["cache_folder"] = cache_dir
        logger.info("加载句向量模型 %s ...", cfg.model_name)
        self.model = SentenceTransformer(cfg.model_name, **kwargs)
        self.model.max_seq_length = cfg.max_seq_length

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=self.cfg.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        emb_a = self.encode_texts(df["text_a"].fillna("").astype(str).tolist())
        emb_b = self.encode_texts(df["text_b"].fillna("").astype(str).tolist())
        if self.cfg.pair_feature == "concat":
            feats = np.concatenate([emb_a, emb_b], axis=1)
        elif self.cfg.pair_feature == "concat_diff":
            feats = np.concatenate([emb_a, emb_b, np.abs(emb_a - emb_b)], axis=1)
        else:  # 配置校验已限制，这里兜底
            raise ValueError(f"未知 pair_feature: {self.cfg.pair_feature}")
        return feats.astype(np.float32)


class EmbeddingLogReg:
    """在给定特征矩阵上训练逻辑回归的小封装，可在验证集上选择 C。"""

    def __init__(self, cfg: EmbeddingConfig, seed: int = 42):
        self.cfg = cfg
        self.seed = seed
        self.clf_: Optional[LogisticRegression] = None
        self.n_classes_: int = 0
        self.label_names_: List[str] = []
        self.best_C_: float = float(cfg.Cs[0])
        self.tuning_: List[dict] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        label_names: Optional[Sequence[str]] = None,
    ) -> "EmbeddingLogReg":
        y_train = np.asarray(y_train, dtype=int)
        if label_names is None:
            label_names = [str(i) for i in range(int(y_train.max()) + 1)]
        self.label_names_ = list(label_names)
        self.n_classes_ = len(self.label_names_)
        y_val_arr = np.asarray(y_val, dtype=int) if y_val is not None else None

        self.tuning_ = []
        best = None
        for C in self.cfg.Cs:
            clf = LogisticRegression(
                C=float(C),
                class_weight=self.cfg.class_weight,
                max_iter=self.cfg.max_iter,
                solver="lbfgs",
                random_state=self.seed,
            )
            clf.fit(X_train, y_train)
            rec = {"C": float(C), "val_macro_f1": None}
            if X_val is not None and y_val_arr is not None and len(y_val_arr):
                probs = expand_proba(clf.predict_proba(X_val), clf.classes_, self.n_classes_)
                rec["val_macro_f1"] = round(
                    float(
                        f1_score(
                            y_val_arr,
                            probs.argmax(1),
                            labels=list(range(self.n_classes_)),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    4,
                )
            self.tuning_.append(rec)
            if best is None or (
                rec["val_macro_f1"] is not None
                and (best[0] is None or rec["val_macro_f1"] > best[0])
            ):
                best = (rec["val_macro_f1"], clf, rec)
        assert best is not None
        _, self.clf_, rec = best
        self.best_C_ = rec["C"]
        logger.info("Embedding+LR 训练完成: best C=%s (val_macro_f1=%s)", self.best_C_, rec["val_macro_f1"])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.clf_ is None:
            raise RuntimeError("模型尚未训练或加载")
        return expand_proba(self.clf_.predict_proba(X), self.clf_.classes_, self.n_classes_)

    def save(self, directory: str | Path) -> Path:
        directory = ensure_dir(directory)
        joblib.dump(
            {
                "clf": self.clf_,
                "n_classes": self.n_classes_,
                "label_names": self.label_names_,
                "best_C": self.best_C_,
                "tuning": self.tuning_,
            },
            directory / "embed_lr.joblib",
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "EmbeddingLogReg":
        state = joblib.load(Path(directory) / "embed_lr.joblib")
        obj = cls.__new__(cls)
        obj.cfg = None  # type: ignore[assignment]
        obj.seed = 42
        obj.clf_ = state["clf"]
        obj.n_classes_ = state["n_classes"]
        obj.label_names_ = state["label_names"]
        obj.best_C_ = state["best_C"]
        obj.tuning_ = state.get("tuning", [])
        return obj
