"""配置加载：YAML -> 嵌套 dataclass，附带路径解析与轻量校验。

设计目标：
- configs/config.yaml 是唯一事实来源，脚本之间共享同一套超参；
- 未知字段直接报错，避免拼写错误被静默忽略；
- 相对路径统一相对 config 文件所在目录解析，保证任意工作目录可运行。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, get_type_hints

import yaml


@dataclass
class PathsConfig:
    data_dir: str = "data"
    output_dir: str = "outputs"
    hf_cache_dir: str = ""


@dataclass
class SourceConfig:
    hf_name: str = "ailsntua/QEvasion"
    hf_config: Optional[str] = None
    val_ratio: float = 0.15
    label_names: List[str] = field(
        default_factory=lambda: ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
    )


@dataclass
class LocalMigrationSpec:
    path: str = ""
    text_a_col: str = "text_a"
    text_b_col: str = "text_b"
    label_col: str = "label"
    group_col: str = ""
    split_col: str = ""
    test_split_values: List[str] = field(default_factory=lambda: ["test", "validation", "dev"])
    label_names: List[str] = field(default_factory=list)


@dataclass
class MigrationConfig:
    name: str = "qnli"
    max_train: int = 6000
    max_test: int = 0
    val_ratio: float = 0.15
    direct_label_map: Optional[Dict[int, int]] = field(default_factory=lambda: {0: 0, 1: 1, 2: 1})
    local: LocalMigrationSpec = field(default_factory=LocalMigrationSpec)


@dataclass
class FixedTFIDFParams:
    ngram_range: List[int] = field(default_factory=lambda: [1, 2])
    class_weight: Optional[str] = "balanced"
    C: float = 2.0


@dataclass
class TFIDFConfig:
    tune_on_val: bool = True
    ngram_ranges: List[List[int]] = field(default_factory=lambda: [[1, 1], [1, 2]])
    class_weights: List[Optional[str]] = field(default_factory=lambda: [None, "balanced"])
    Cs: List[float] = field(default_factory=lambda: [2.0])
    fixed: FixedTFIDFParams = field(default_factory=FixedTFIDFParams)
    min_df: int = 2
    max_features: int = 60000
    sublinear_tf: bool = True
    strip_accents: Optional[str] = "unicode"
    max_iter: int = 2000


@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-base-en-v1.5"
    batch_size: int = 64
    max_seq_length: int = 384
    pair_feature: str = "concat_diff"
    Cs: List[float] = field(default_factory=lambda: [1.0])
    class_weight: Optional[str] = "balanced"
    max_iter: int = 3000


@dataclass
class TransformerConfig:
    model_name: str = "bert-base-uncased"
    max_length: int = 384
    train_batch_size: int = 16
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 4
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 2
    use_class_weights: bool = False
    precision: str = "auto"
    save_model: bool = True


@dataclass
class DataEfficiencyConfig:
    fractions: List[float] = field(default_factory=lambda: [0.1, 0.3, 1.0])
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    models: List[str] = field(default_factory=lambda: ["tfidf", "embedding", "transformer"])


@dataclass
class LabelHierarchyConfig:
    models: List[str] = field(default_factory=lambda: ["tfidf"])


@dataclass
class ExtensionsConfig:
    data_efficiency: DataEfficiencyConfig = field(default_factory=DataEfficiencyConfig)
    label_hierarchy: LabelHierarchyConfig = field(default_factory=LabelHierarchyConfig)


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    seed: int = 42
    device: str = "auto"
    source: SourceConfig = field(default_factory=SourceConfig)
    migration: MigrationConfig = field(default_factory=MigrationConfig)
    tfidf: TFIDFConfig = field(default_factory=TFIDFConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    extensions: ExtensionsConfig = field(default_factory=ExtensionsConfig)

    # 非 YAML 字段
    base_dir: Path = field(default_factory=Path.cwd, init=False, repr=False)

    @property
    def cache_dir(self) -> Optional[str]:
        return self.paths.hf_cache_dir or None

    @property
    def data_dir(self) -> Path:
        return Path(self.paths.data_dir)

    @property
    def output_dir(self) -> Path:
        return Path(self.paths.output_dir)

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


def _build_dataclass(cls: type, data: Optional[dict], path: str = "") -> Any:
    """把嵌套 dict 递归转换为 dataclass；未知字段抛 ValueError。"""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"配置节点 {path or cls.__name__} 应为映射，实际为 {type(data).__name__}")
    hints = get_type_hints(cls)
    valid_names = {f.name for f in fields(cls) if f.init}
    unknown = set(data) - valid_names
    if unknown:
        raise ValueError(f"配置节点 {path or cls.__name__} 存在未知字段: {sorted(unknown)}")
    kwargs: Dict[str, Any] = {}
    for f in fields(cls):
        if not f.init or f.name not in data:
            continue
        val = data[f.name]
        ftype = hints[f.name]
        if dataclasses.is_dataclass(ftype) and isinstance(val, dict):
            kwargs[f.name] = _build_dataclass(ftype, val, f"{path}.{f.name}".lstrip("."))
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    """读取 YAML 配置并解析相对路径。"""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg: Config = _build_dataclass(Config, raw)

    # 约定：configs/config.yaml -> 项目根目录；其它位置则相对配置文件所在目录
    base = path.parent.parent if path.parent.name == "configs" else path.parent
    cfg.base_dir = base.resolve()
    for attr in ("data_dir", "output_dir", "hf_cache_dir"):
        value = getattr(cfg.paths, attr)
        if value:
            p = Path(value)
            if not p.is_absolute():
                setattr(cfg.paths, attr, str((base / p).resolve()))
    local_path = cfg.migration.local.path
    if local_path and not Path(local_path).is_absolute():
        cfg.migration.local.path = str((base / local_path).resolve())

    # 标签映射的键统一成 int（YAML 可能给出 int 或 str）
    dmap = cfg.migration.direct_label_map
    if dmap is not None:
        cfg.migration.direct_label_map = {int(k): int(v) for k, v in dmap.items()}

    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    if cfg.migration.name not in {"qnli", "lcqmc", "local"}:
        raise ValueError(f"migration.name 不支持: {cfg.migration.name}")
    if cfg.device not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"device 仅支持 auto/cuda/cpu，得到 {cfg.device}")
    if cfg.transformer.precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError(f"transformer.precision 非法: {cfg.transformer.precision}")
    if cfg.embedding.pair_feature not in {"concat", "concat_diff"}:
        raise ValueError(f"embedding.pair_feature 仅支持 concat / concat_diff")
    if not (0.0 < cfg.source.val_ratio < 0.5):
        raise ValueError("source.val_ratio 应在 (0, 0.5) 内")
    if not (0.0 < cfg.migration.val_ratio < 0.5):
        raise ValueError("migration.val_ratio 应在 (0, 0.5) 内")
    if len(cfg.source.label_names) != 3:
        raise ValueError("source.label_names 需为 3 个类别")
    if cfg.extensions.data_efficiency.seeds == []:
        raise ValueError("extensions.data_efficiency.seeds 不能为空")
