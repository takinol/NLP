"""基线 B-2：预训练 Transformer 句对分类微调（BERT / RoBERTa 等）。

实现要点：
- 句对输入：tokenizer(text_a, text_b) -> [CLS] a [SEP] b [SEP]；
- 训练：AdamW + 线性 warmup 调度 + 梯度裁剪 + 混合精度（V100 自动 fp16，Ampere+ 自动 bf16）；
- 模型选择：按验证集 Macro-F1 保存最优 checkpoint 并早停；
- 输出：每样本类别概率、指标、可选保存 checkpoint 供“直接迁移”复用。
"""
from __future__ import annotations

import contextlib
import copy
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import TransformerConfig
from ..utils import ensure_dir, get_logger, sanitize_name, save_json

logger = get_logger(__name__)

try:  # 仅在真正使用 Transformer 模型时才要求 torch
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError as e:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = e
else:
    _TORCH_IMPORT_ERROR = None


class PairDataset(Dataset):
    """预分词后的句对数据集（动态 padding 在 collator 中完成）。"""

    def __init__(self, encodings, labels: Optional[np.ndarray] = None):
        self.keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in encodings]
        self.encodings = {k: encodings[k] for k in self.keys}
        self.length = len(encodings["input_ids"])
        self.labels = labels

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict:
        item = {k: self.encodings[k][idx] for k in self.keys}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


class PairCollator:
    """把变长序列 padding 成 batch 张量。"""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: List[Dict]) -> Dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        out: Dict[str, "torch.Tensor"] = {}
        for key in ("input_ids", "attention_mask", "token_type_ids"):
            if key not in batch[0]:
                continue
            fill = self.pad_token_id if key == "input_ids" else 0
            tensor = torch.full((bsz, max_len), fill, dtype=torch.long)
            for i, x in enumerate(batch):
                seq = x[key]
                tensor[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            out[key] = tensor
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out


class TransformerClassifier:
    def __init__(
        self,
        cfg: TransformerConfig,
        num_labels: int,
        seed: int = 42,
        device: str = "cpu",
        cache_dir: Optional[str] = None,
        label_names: Optional[Sequence[str]] = None,
    ):
        if _TORCH_IMPORT_ERROR is not None:
            raise ImportError(f"需要安装 torch 与 transformers: {_TORCH_IMPORT_ERROR}")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.cfg = cfg
        self.num_labels = int(num_labels)
        self.seed = int(seed)
        self.cache_dir = cache_dir
        self.label_names_ = list(label_names) if label_names is not None else [
            f"Class {i}" for i in range(self.num_labels)
        ]
        self.device = torch.device(device)
        self.model_name = cfg.model_name

        logger.info(
            "加载 Transformer 模型 %s (num_labels=%d) -> %s", cfg.model_name, self.num_labels, self.device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, cache_dir=cache_dir)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=self.num_labels,
            cache_dir=cache_dir,
            ignore_mismatched_sizes=True,
        )
        self.model.to(self.device)
        self.precision_ = self._resolve_precision()
        self.collator_ = PairCollator(self.tokenizer.pad_token_id)
        self.history_: List[Dict] = []
        self.best_epoch_: int = -1

    # ------------------------------------------------------------------
    def _resolve_precision(self) -> str:
        p = self.cfg.precision
        if p == "auto":
            if self.device.type == "cuda" and torch.cuda.is_available():
                major = torch.cuda.get_device_capability(self.device.index or 0)[0]
                if major >= 8:
                    p = "bf16"
                elif major >= 7:
                    p = "fp16"  # V100 (sm_70)：Volta 不支持 bf16，只能用 fp16
                else:
                    p = "fp32"
            else:
                p = "fp32"
        if p in {"fp16", "bf16"} and self.device.type != "cuda":
            logger.warning("非 CUDA 设备不支持 %s，改用 fp32", p)
            p = "fp32"
        return p

    def _autocast(self):
        if self.precision_ == "fp16":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        if self.precision_ == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _make_dataset(self, df: pd.DataFrame, label_col: str = "label") -> PairDataset:
        texts_a = df["text_a"].fillna("").astype(str).tolist()
        texts_b = df["text_b"].fillna("").astype(str).tolist()
        enc = self.tokenizer(
            texts_a,
            texts_b,
            truncation=True,
            max_length=self.cfg.max_length,
            padding=False,
        )
        labels = None
        if label_col in df.columns and df[label_col].notna().all():
            labels = df[label_col].astype(int).to_numpy()
        return PairDataset(enc, labels)

    def _make_loader(self, ds: PairDataset, batch_size: int, shuffle: bool = False) -> DataLoader:
        generator = None
        if shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collator_,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
            generator=generator,
        )

    def _to_device(self, batch: Dict) -> Dict:
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _eval_loader(self, loader: DataLoader, n_classes: int) -> tuple[np.ndarray, np.ndarray, float]:
        self.model.eval()
        probs_all, labels_all, losses = [], [], []
        criterion = torch.nn.CrossEntropyLoss()
        for batch in loader:
            batch = self._to_device(batch)
            labels = batch.pop("labels", None)
            logits = self.model(**batch).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float32)
            probs_all.append(probs)
            if labels is not None:
                losses.append(float(criterion(logits.float(), labels).item()) * len(labels))
                labels_all.append(labels.cpu().numpy())
        probs_np = np.concatenate(probs_all, axis=0) if probs_all else np.zeros((0, n_classes), dtype=np.float32)
        y_np = np.concatenate(labels_all, axis=0) if labels_all else np.zeros((0,), dtype=int)
        avg_loss = float(sum(losses) / max(1, len(y_np))) if losses else float("nan")
        return y_np, probs_np, avg_loss

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        label_col: str = "label",
    ) -> "TransformerClassifier":
        from sklearn.metrics import f1_score
        from transformers import get_linear_schedule_with_warmup

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        train_ds = self._make_dataset(train_df, label_col)
        train_loader = self._make_loader(train_ds, self.cfg.train_batch_size, shuffle=True)
        val_loader = None
        if val_df is not None and len(val_df):
            val_loader = self._make_loader(
                self._make_dataset(val_df, label_col), self.cfg.eval_batch_size, shuffle=False
            )

        class_weight = None
        if self.cfg.use_class_weights:
            y = train_ds.labels if train_ds.labels is not None else np.array([])
            counts = np.bincount(y, minlength=self.num_labels).astype(np.float32)
            counts[counts == 0] = 1.0
            weights = len(y) / (self.num_labels * counts)
            class_weight = torch.tensor(weights, dtype=torch.float32, device=self.device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weight)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.learning_rate, weight_decay=self.cfg.weight_decay
        )
        steps_per_epoch = max(1, math.ceil(len(train_ds) / self.cfg.train_batch_size))
        total_steps = steps_per_epoch * self.cfg.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * self.cfg.warmup_ratio),
            num_training_steps=total_steps,
        )
        use_fp16 = self.precision_ == "fp16"
        try:
            from torch.amp import GradScaler

            scaler = GradScaler("cuda", enabled=use_fp16)
        except Exception:  # 兼容较旧 PyTorch
            scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

        self.history_ = []
        best_state = None
        best_val_f1 = -1.0
        patience_left = self.cfg.early_stopping_patience

        logger.info(
            "开始微调: model=%s train=%d val=%d epochs=%d bs=%d max_len=%d lr=%g precision=%s",
            self.cfg.model_name,
            len(train_df),
            len(val_df) if val_df is not None else 0,
            self.cfg.num_epochs,
            self.cfg.train_batch_size,
            self.cfg.max_length,
            self.cfg.learning_rate,
            self.precision_,
        )
        for epoch in range(1, self.cfg.num_epochs + 1):
            t_epoch = time.perf_counter()
            self.model.train()
            total_loss, seen = 0.0, 0
            for batch in train_loader:
                batch = self._to_device(batch)
                labels = batch.pop("labels")
                optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    logits = self.model(**batch).logits
                    loss = criterion(logits.float(), labels)
                if use_fp16:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                total_loss += float(loss.item()) * len(labels)
                seen += len(labels)

            rec = {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, seen), 4),
                "epoch_seconds": round(time.perf_counter() - t_epoch, 1),
            }
            if val_loader is not None:
                y_val, probs_val, val_loss = self._eval_loader(val_loader, self.num_labels)
                val_pred = probs_val.argmax(1)
                val_f1 = float(
                    f1_score(
                        y_val, val_pred, labels=list(range(self.num_labels)), average="macro", zero_division=0
                    )
                )
                val_acc = float((val_pred == y_val).mean()) if len(y_val) else 0.0
                rec.update(
                    {"val_loss": round(float(val_loss), 4), "val_accuracy": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)}
                )
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
                    self.best_epoch_ = epoch
                    patience_left = self.cfg.early_stopping_patience
                else:
                    patience_left -= 1
            self.history_.append(rec)
            logger.info("epoch %d/%d %s", epoch, self.cfg.num_epochs, rec)
            if val_loader is not None and patience_left <= 0:
                logger.info("验证集 Macro-F1 连续未提升，早停于 epoch %d", epoch)
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)
            logger.info("恢复验证集最佳模型 (epoch=%d, val_macro_f1=%.4f)", self.best_epoch_, best_val_f1)
        return self

    # ------------------------------------------------------------------
    def predict_proba(self, df: pd.DataFrame, label_col: str = "label") -> np.ndarray:
        ds = self._make_dataset(df, label_col)
        loader = self._make_loader(ds, self.cfg.eval_batch_size, shuffle=False)
        _, probs, _ = self._eval_loader(loader, self.num_labels)
        return probs

    # ------------------------------------------------------------------
    def save(self, directory: str | Path, extra_meta: Optional[Dict] = None) -> Path:
        directory = ensure_dir(directory)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        meta = {
            "model_name": self.model_name,
            "num_labels": self.num_labels,
            "label_names": self.label_names_,
            "max_length": self.cfg.max_length,
            "precision": self.precision_,
            "seed": self.seed,
            "best_epoch": self.best_epoch_,
            "history": self.history_,
            "config": asdict(self.cfg),
            "extra": extra_meta or {},
        }
        save_json(meta, directory / "trainer_meta.json")
        return directory

    @classmethod
    def load(cls, directory: str | Path, device: str = "cpu") -> "TransformerClassifier":
        if _TORCH_IMPORT_ERROR is not None:
            raise ImportError(f"需要安装 torch 与 transformers: {_TORCH_IMPORT_ERROR}")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        directory = Path(directory)
        meta = __import__("json").loads((directory / "trainer_meta.json").read_text(encoding="utf-8"))
        cfg = TransformerConfig(**meta["config"])
        obj = cls.__new__(cls)
        obj.cfg = cfg
        obj.num_labels = int(meta["num_labels"])
        obj.seed = int(meta.get("seed", 42))
        obj.cache_dir = None
        obj.label_names_ = list(meta.get("label_names") or [])
        obj.device = torch.device(device)
        obj.model_name = meta.get("model_name", cfg.model_name)
        obj.tokenizer = AutoTokenizer.from_pretrained(directory)
        if obj.tokenizer.pad_token_id is None:
            obj.tokenizer.pad_token = obj.tokenizer.eos_token
        obj.model = AutoModelForSequenceClassification.from_pretrained(directory)
        obj.model.to(obj.device)
        obj.precision_ = obj._resolve_precision()
        obj.collator_ = PairCollator(obj.tokenizer.pad_token_id)
        obj.history_ = list(meta.get("history") or [])
        obj.best_epoch_ = int(meta.get("best_epoch", -1))
        return obj
