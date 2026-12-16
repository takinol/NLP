# 期末大作业实验结果汇总

- 随机种子：42；配置文件：`configs/config.yaml`；迁移数据集：`qnli`
- 所有指标由 `scripts/build_tables.py` 从 `outputs/` 中的 metrics.json 汇总，保证与预测文件一致。

## 表 1 数据统计

| 数据划分 | 样本数 | 标签分布 | 平均问题词数 | 平均回答词数 | 平均问题字符 | 平均回答字符 |
|---|---|---|---|---|---|---|
| QEvasion train | 2873 | Clear Reply: 885，Ambivalent Reply: 1693，Clear Non-Reply: 295 | 14.31 | 290.95 | 83.46 | 1648.94 |
| QEvasion val | 499 | Clear Reply: 147，Ambivalent Reply: 298，Clear Non-Reply: 54 | 15.34 | 300.59 | 89.19 | 1703.32 |
| QEvasion test | 308 | Clear Reply: 79，Ambivalent Reply: 206，Clear Non-Reply: 23 | 15.26 | 326.31 | 88.37 | 1856.25 |
| QNLI train | 5100 | Entailment: 2550，Not Entailment: 2550 | 9.82 | 26.51 | 57.87 | 165.52 |
| QNLI val | 900 | Entailment: 450，Not Entailment: 450 | 9.76 | 26.47 | 57.3 | 164.81 |
| QNLI test | 5463 | Entailment: 2702，Not Entailment: 2761 | 10.04 | 27.59 | 58.93 | 171.21 |

- QEvasion 来源泄漏检查：官方 train/test 共享访谈分组（title+date）0 个，涉及测试样本 0 条（0.0%）；跨划分完全重复文本对 0 对。
- QNLI 来源泄漏检查：跨 train/test 重叠分组 0 个，涉及测试样本 0 条；跨划分完全重复文本对 0 对。
- QEvasion 清洗记录：{"train": {"raw_rows": 3448, "missing_text_rows": 0, "invalid_label_rows": 0, "dropped_empty_or_invalid": 0, "dropped_duplicates": 76, "clean_rows": 3372}, "test": {"raw_rows": 308, "missing_text_rows": 0, "invalid_label_rows": 0, "dropped_empty_or_invalid": 0, "dropped_duplicates": 0, "clean_rows": 308}}
- 迁移数据清洗记录：{"train": {"raw_rows": 104743, "missing_text_rows": 0, "invalid_label_rows": 0, "dropped_empty_or_invalid": 0, "dropped_duplicates": 0, "clean_rows": 104743}, "test": {"raw_rows": 5463, "missing_text_rows": 0, "invalid_label_rows": 0, "dropped_empty_or_invalid": 0, "dropped_duplicates": 0, "clean_rows": 5463}}

## 表 2 训练配置记录

| 模型 | 文本表示 / 向量维度 | 最大长度 | 学习率 | 训练轮数 | 随机种子 | 其他 |
|---|---|---|---|---|---|---|
| TF-IDF + LR | TF-IDF(ngram=[1, 1], 维度 10768) | 不限（词袋） | - | - | 42 | C=2.0，class_weight=balanced |
| Sentence-Transformer + LR | BAAI/bge-base-en-v1.5（2304 维，concat_diff） | 512 | -（编码器冻结） | - | 42 | LR C=1.0，class_weight=balanced |
| Transformer 微调（bert-base-uncased） | 上下文表示（[CLS]） | 512 | 2e-05 | 最多 4（早停，最佳 epoch=4） | 42 | batch=16，AdamW，warmup=0.1，precision=fp16 |

## 表 3 模型总体性能（QEvasion 官方测试集）

| 模型 | n | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|---|
| 多数类基线 | 308 | 0.6688 | 0.2229 | 0.3333 | 0.2672 | 0.5361 |
| TF-IDF + LR | 308 | 0.6169 | 0.4248 | 0.4058 | 0.4096 | 0.5923 |
| Sentence-Transformer + LR | 308 | 0.5909 | 0.5070 | 0.5300 | 0.5061 | 0.6104 |
| Transformer 微调 | 308 | 0.6851 | 0.6885 | 0.4994 | 0.5329 | 0.6704 |

### 表 4 最佳模型类别级结果（Transformer 微调，Macro-F1=0.5329）

| 类别 | 样本数 | Precision | Recall | F1 |
|---|---|---|---|---|
| Clear Reply | 79 | 0.4865 | 0.4557 | 0.4706 |
| Ambivalent Reply | 206 | 0.7456 | 0.8252 | 0.7834 |
| Clear Non-Reply | 23 | 0.8333 | 0.2174 | 0.3448 |


## 表 7 原任务与迁移任务对比

| 实验设置 | 训练数据 | 评估数据 | Accuracy | Macro-F1 | 备注 |
|---|---|---|---|---|---|
| 原方法基线（Transformer 微调） | QEvasion train(+val) | QEvasion test | 0.6851 | 0.5329 | 源标签空间（3 类） |
| 迁移数据多数类基线 | QNLI train 多数类 | QNLI test | 0.4946 | 0.3309 | 目标标签空间（2 类） |
| 直接迁移（TF-IDF + LR） | QEvasion train（源模型） | QNLI test | 0.5052 | 0.3493 | zero-shot，仅按标签映射聚合概率 |
| 直接迁移（Sentence-Transformer + LR） | QEvasion train（源模型） | QNLI test | 0.6332 | 0.6121 | zero-shot，仅按标签映射聚合概率 |
| 直接迁移（Transformer 微调） | QEvasion train（源模型） | QNLI test | 0.7124 | 0.7124 | zero-shot，仅按标签映射聚合概率 |
| 适配后训练（TF-IDF + LR） | QNLI train（+val 选模） | QNLI test | 0.5680 | 0.5675 | 目标域重新训练/微调 |
| 适配后训练（Sentence-Transformer + LR） | QNLI train（+val 选模） | QNLI test | 0.7611 | 0.7611 | 目标域重新训练/微调 |
| 适配后训练（Transformer 微调） | QNLI train（+val 选模） | QNLI test | 0.8504 | 0.8504 | 目标域重新训练/微调 |


## 扩展一：标签层级结果

- train 标注样本 2873 条；层级一致性（每个细类只对应唯一粗类）= **1.0000**，违例 0 条。
- 由数据归纳的层级映射：Explicit→Clear Reply；Implicit→Ambivalent Reply；Dodging→Ambivalent Reply；General→Ambivalent Reply；Deflection→Ambivalent Reply；Partial/half-answer→Ambivalent Reply；Declining to answer→Clear Non-Reply；Claims ignorance→Clear Non-Reply；Clarification→Clear Non-Reply

| 模型 | 直接三分类 Acc | 直接三分类 Macro-F1 | 先细后粗（边际化）Acc | 先细后粗（边际化）Macro-F1 | 细粒度九分类 Macro-F1 |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.6212 | 0.5224 | 0.6192 | 0.3783 | 0.2793 |

> 说明：以上结果在 QEvasion 验证集（val）上评估，因为官方 test 未提供 evasion_label。

## 扩展二：数据效率结果（目标域迁移数据）

- 数据量：train pool=5100 条（100%），每个比例重复 3 个随机种子，报告均值 ± 标准差。

| 模型 | 比例 | n_train | Accuracy（均值±标准差） | Macro-F1（均值±标准差） | 相对 100% Macro-F1 |
|---|---|---|---|---|---|
| Sentence-Transformer + LR | 10% | 510 | 0.7291 ± 0.0068 | 0.7291 ± 0.0068 | 95.80% |
| Sentence-Transformer + LR | 30% | 1530 | 0.7456 ± 0.0057 | 0.7456 ± 0.0057 | 97.97% |
| Sentence-Transformer + LR | 100% | 5100 | 0.7611 ± 0.0000 | 0.7611 ± 0.0000 | 100.00% |
| TF-IDF + LR | 10% | 510 | 0.5254 ± 0.0049 | 0.5210 ± 0.0031 | 92.68% |
| TF-IDF + LR | 30% | 1530 | 0.5403 ± 0.0060 | 0.5358 ± 0.0055 | 95.31% |
| TF-IDF + LR | 100% | 5100 | 0.5643 ± 0.0000 | 0.5622 ± 0.0000 | 100.00% |
| Transformer 微调 | 10% | 510 | 0.7471 ± 0.0098 | 0.7471 ± 0.0098 | 87.88% |
| Transformer 微调 | 30% | 1530 | 0.8063 ± 0.0134 | 0.8060 ± 0.0137 | 94.81% |
| Transformer 微调 | 100% | 5100 | 0.8501 ± 0.0032 | 0.8501 ± 0.0032 | 100.00% |

