"""主实验：源任务（QEvasion）基线 + 迁移任务（直接迁移 / 适配后训练）。

用法:
  python scripts/run_main.py --config configs/config.yaml --stage all
  python scripts/run_main.py --config configs/config.yaml --stage source --models majority,tfidf
  python scripts/run_main.py --config configs/config.yaml --stage transfer
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, load_config
from src.data.prepare import ensure_processed
from src.experiment import (
    SUPPORTED_MODELS,
    remap_probs,
    save_evaluation,
    train_and_eval_model,
)
from src.metrics import metric_row
from src.utils import (
    describe_device,
    ensure_dir,
    get_logger,
    resolve_device,
    runtime_info,
    save_json,
    seed_everything,
    setup_logging,
)

logger = get_logger("run_main")


def run_source(cfg: Config, data: dict, device, models: list[str]) -> dict:
    out = ensure_dir(cfg.output_dir / "source")
    src, names = data["source"], data["meta"]["source"]["label_names"]
    results = {}
    for model in models:
        logger.info(">>> [源任务] 训练/评估 %s", model)
        run_dir = out / model
        payload = train_and_eval_model(
            model, cfg, src["train"], src["val"], src["test"], names,
            run_dir=run_dir, dataset="qevasion", setting="source", device=device,
        )
        results[model] = metric_row(payload)
    return results


def run_adapted(cfg: Config, data: dict, device, models: list[str]) -> dict:
    out = ensure_dir(cfg.output_dir / "transfer" / "adapted")
    mig, names = data["migration"], data["meta"]["migration"]["label_names"]
    results = {}
    for model in models:
        logger.info(">>> [迁移-适配后训练] %s on %s", model, cfg.migration.name)
        run_dir = out / model
        payload = train_and_eval_model(
            model, cfg, mig["train"], mig["val"], mig["test"], names,
            run_dir=run_dir, dataset=cfg.migration.name, setting="adapted_retrain", device=device,
        )
        results[model] = metric_row(payload)
    return results


def run_direct(cfg: Config, data: dict, device, models: list[str]) -> dict:
    """直接迁移：源任务模型不接触目标域训练数据，直接预测迁移测试集并按映射聚合概率。"""
    out_root = ensure_dir(cfg.output_dir / "transfer" / "direct")
    label_map = cfg.migration.direct_label_map
    if label_map is None:
        msg = "direct_label_map 为 null，跳过直接迁移（该迁移任务的标签语义无法与源任务建立映射）"
        logger.warning(msg)
        save_json({"skipped": True, "reason": msg}, out_root / "skipped.json")
        return {}

    src_names = data["meta"]["source"]["label_names"]
    tgt_names = data["meta"]["migration"]["label_names"]
    n_src, n_tgt = len(src_names), len(tgt_names)
    bad_keys = [k for k in label_map if not (0 <= int(k) < n_src)]
    if bad_keys:
        raise ValueError(f"direct_label_map 含越界源类别 {bad_keys}，源类别数为 {n_src}")
    mig_test = data["migration"]["test"]
    results = {}

    for model in models:
        if model == "majority":
            continue
        src_dir = cfg.output_dir / "source" / model
        logger.info(">>> [直接迁移] 源模型 %s -> %s test", model, cfg.migration.name)

        if model == "tfidf":
            artifact = src_dir / "model" / "model.joblib"
            if not artifact.exists():
                logger.warning("缺少源模型 %s，跳过直接迁移；请先运行 --stage source", artifact)
                continue
            from src.models.tfidf import TfidfLogReg

            clf = TfidfLogReg.load(src_dir / "model")
            probs_src = clf.predict_proba(mig_test)
            extra = {"source_best_params": clf.best_params_}
        elif model == "embedding":
            artifact = src_dir / "model" / "embed_lr.joblib"
            if not artifact.exists():
                logger.warning("缺少源模型 %s，跳过直接迁移；请先运行 --stage source", artifact)
                continue
            from src.models.embedding import EmbeddingFeatureExtractor, EmbeddingLogReg

            lr = EmbeddingLogReg.load(src_dir / "model")
            extractor = EmbeddingFeatureExtractor(cfg.embedding, device=device, cache_dir=cfg.cache_dir)
            probs_src = lr.predict_proba(extractor.transform(mig_test))
            extra = {"embedding_model": cfg.embedding.model_name, "source_C": lr.best_C_}
        elif model == "transformer":
            artifact = src_dir / "model" / "trainer_meta.json"
            if not artifact.exists():
                logger.warning("缺少源模型 checkpoint %s，跳过直接迁移；请先运行 --stage source", artifact)
                continue
            from src.models.transformer import TransformerClassifier

            clf = TransformerClassifier.load(src_dir / "model", device=str(device))
            probs_src = clf.predict_proba(mig_test, label_col="label")
            extra = {"source_model": clf.model_name, "source_best_epoch": clf.best_epoch_}
        else:
            raise ValueError(f"未知模型 {model}")

        probs_tgt = remap_probs(probs_src, label_map, n_tgt)
        payload = save_evaluation(
            out_root / model, probs_tgt, mig_test, tgt_names,
            model_name=model, dataset=cfg.migration.name, setting="direct_transfer", split="test",
            meta={
                "direct_label_map": {str(k): int(v) for k, v in label_map.items()},
                "source_label_names": list(src_names),
                "note": "源任务模型直接预测迁移测试集，按标签映射聚合源类别概率；未使用任何目标域训练数据",
                "runtime": runtime_info(device),
                **extra,
            },
        )
        results[model] = metric_row(payload)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="主实验：源任务 + 迁移")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--stage", choices=["source", "transfer", "all"], default="all")
    parser.add_argument(
        "--models",
        default="majority,tfidf,embedding,transformer",
        help="逗号分隔，可选 majority,tfidf,embedding,transformer",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    logger.info("设备: %s", describe_device(device))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"未知模型: {unknown}，可选 {SUPPORTED_MODELS}")

    data = ensure_processed(cfg)

    if args.stage in ("source", "all"):
        res = run_source(cfg, data, device, models)
        logger.info("源任务完成: %s", res)
    if args.stage in ("transfer", "all"):
        res_adapt = run_adapted(cfg, data, device, models)
        logger.info("适配后训练完成: %s", res_adapt)
        res_direct = run_direct(cfg, data, device, models)
        logger.info("直接迁移完成: %s", res_direct)
    logger.info("全部阶段结束，产物目录: %s", cfg.output_dir)


if __name__ == "__main__":
    main()
