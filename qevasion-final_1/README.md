# QEvasion 上的清晰度识别与跨场景迁移

> 《自然语言处理》2026–2027 学年度第一学期期末大作业  

## 1.总述

- **完整可运行代码**：数据适配器、清洗与分组划分、三类模型（TF-IDF+LR、BGE 句向量+LR、BERT 句对微调）、直接迁移与适配训练、两项扩展（标签层级、数据效率）、误判分析、自动汇总表格。
- **完整实验结果**：每个模型的 `metrics.json`（含运行环境元信息）、逐样本 `predictions_test.csv`（含类别概率）、全部 EDA 与混淆矩阵图、扩展结果表与曲线、误判样本分析、`run_all.log`。

---

## 2. 主要结果摘要

### 源任务：QEvasion 官方测试集（n=308）

| 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| 多数类基线 | 0.6688 | 0.2672 |
| TF-IDF + LR | 0.6169 | 0.4096 |
| BGE + LR | 0.5909 | 0.5061 |
| BERT 微调 | **0.6851** | **0.5329** |

BERT 的类别级 F1：Clear Reply 0.4706、Ambivalent Reply 0.7834、Clear Non-Reply 0.3448（后者召回仅 0.2174）。97 个错误中 80.4% 落在 Clear Reply 与 Ambivalent Reply 之间。

### 跨场景迁移：QNLI 测试集（n=5463）

| 设置 | TF-IDF | BGE + LR | BERT 微调 |
|---|---:|---:|---:|
| 直接迁移（Macro-F1） | 0.3493 | 0.6121 | **0.7124** |
| 适配后训练（Macro-F1） | 0.5675 | 0.7611 | **0.8504** |

---

## 3. 目录结构

```
qevasion-final/
├── configs/config.yaml              # 唯一事实来源：数据/模型/扩展全部超参
├── requirements.txt                 # 依赖版本锁定
├── scripts/
│   ├── prepare_data.py              # 下载/清洗/防泄漏划分/缓存
│   ├── eda.py                       # 标签、长度、来源分布图与摘要
│   ├── run_main.py                  # 源任务 + 迁移（直接迁移/适配训练）
│   ├── run_extension.py             # 标签层级 / 数据效率
│   ├── error_analysis.py            # 典型误判样本选取与输出
│   ├── build_tables.py              # report_tables.md + 混淆矩阵
│   ├── plot_transfer_summary.py     # 报告图 6 的对比柱状图
│   └── run_all.sh                   # 一键全流程
├── src/
│   ├── data/adapters.py             # QEvasion / QNLI / LCQMC / 本地文件统一适配器
│   ├── data/prepare.py              # 清洗、分组划分、子采样、泄漏检查
│   ├── models/{tfidf,embedding,transformer}.py
│   ├── config.py / metrics.py / plots.py / experiment.py
│   ├── extensions.py / analysis.py / report.py / utils.py
│   └── __init__.py
├── tests/test_pipeline.py           # 16 个合成数据单元测试
└── outputs/
    ├── report_tables.md / eda_summary.md / run_all.log
    ├── figures/                     # EDA 4 张 + 混淆矩阵 9 张 + 迁移对比图 1 张
    ├── error_analysis/              # 源任务/迁移任务误判样本 md + csv
    ├── source/*/                    # 每个模型的 metrics.json 与 predictions_test.csv
    ├── transfer/{direct,adapted}/*/ # 同上
    └── extensions/
        ├── label_hierarchy/         # 交叉表、一致性统计、三种聚合的 metrics 与预测
        └── data_efficiency/         # results_summary.csv、results_raw.csv、曲线图
```

统一字段：`id, text_a, text_b, label, label_name, group, fine_label, fine_label_name, president, title`。  
QEvasion：`text_a=question`，`text_b=interview_answer`，`label=clarity_label`（HF 中的 `Ambivalent` 归一化为 `Ambivalent Reply`），`fine_label=evasion_label`，`group=title+date`。QNLI：`text_a=question`，`text_b=sentence`，二分类标签。

---

## 4. 环境搭建与运行

```bash
conda create -n qevasion python=3.10 -y && conda activate qevasion
python -m pip install --upgrade pip
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121  
pip install -r requirements.txt
python -m pytest tests -q     

export HF_ENDPOINT=https://hf-mirror.com   
bash scripts/run_all.sh
```

版本：Python 3.10.22、torch 2.4.1+cu121、transformers 4.44.2、datasets 2.21.0、sentence-transformers 3.1.1、scikit-learn 1.5.2、numpy 1.26.4、pandas 2.2.2。V100（sm_70）不支持 bf16，代码自动选 fp16 AMP。

---

## 5. 关键设计说明

1. **防泄漏**：QEvasion 保留官方 train/test，从官方 train 按访谈（`title+date`）整组划出 15% 验证集；官方两侧共享分组 0 个，跨划分重复问答对 0 对；训练集去重 76 条（3448→3372）。QNLI 从 104,743 条中分层抽样 6000 条，划出 900 条验证，官方 validation 5463 条作为测试。
2. **统一指标**：Accuracy、Macro-P/R/F1、Weighted-F1、类别级指标与行归一化混淆矩阵；主指标 Macro-F1（测试集不均衡比 8.96）。
3. **直接迁移**：源模型不接触目标域训练数据，`p(Ent)=p(Clear Reply)`，`p(Not)=p(Amb)+p(Non)`；适配后训练在 QNLI 上重训/微调，二者对照分离“表示能否迁移”与“标签空间如何对齐”。
4. **扩展设计**：标签层级在 train 上归纳 3×9 映射，比较直接三分类与两种“先细后粗”聚合；数据效率在 10%/30%/100% × 种子 42/43/44 上比较三种模型，TF-IDF 使用固定超参避免逐比例调参。
5. **可复现**：全局种子 42；配置签名变化自动重建缓存；每个 `metrics.json` 的 `meta.runtime` 记录 GPU、CUDA、包版本、时间戳与命令行。

---

## 6. 切换迁移数据集

- LCQMC（中文）：`migration.name: lcqmc`，`embedding.model_name: BAAI/bge-base-zh-v1.5`，`transformer.model_name: bert-base-chinese`，`direct_label_map: null`。
- WildGuardMix / EZ-STANCE（本地文件）：整理成含文本 A、文本 B、标签、split 列的 jsonl/csv/parquet，在 `migration.local` 中指定 `path`、`text_a_col`、`text_b_col`、`label_col`、`split_col`、`label_names`，并把 `direct_label_map` 置空（语义不对应时不做直接迁移）。
