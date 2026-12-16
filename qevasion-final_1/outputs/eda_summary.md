# EDA 摘要

## QEvasion 源任务

| 划分 | n | 类别分布 | 不平衡比(多数/少数) | 问题平均词数 | 回答平均词数 | 回答中位词数 |
|---|---|---|---|---|---|---|
| train | 2873 | {'Clear Reply': 885, 'Ambivalent Reply': 1693, 'Clear Non-Reply': 295} | 5.74 | 14.31 | 290.95 | 206.0 |
| val | 499 | {'Clear Reply': 147, 'Ambivalent Reply': 298, 'Clear Non-Reply': 54} | 5.52 | 15.34 | 300.59 | 229.0 |
| test | 308 | {'Clear Reply': 79, 'Ambivalent Reply': 206, 'Clear Non-Reply': 23} | 8.96 | 15.26 | 326.31 | 291.5 |

- 官方 train/test 划分为原始数据保留；train 内部按访谈分组（title+date）划出验证集（val_ratio=0.15），保证同一场发布会不跨 train/val。
- 来源泄漏：官方 train 与 test 有 0 个重叠访谈分组（title+date），覆盖 0 条测试样本（0.0%）；跨划分完全重复问答对 0 对。
- 清洗统计：{'train': {'raw_rows': 3448, 'missing_text_rows': 0, 'invalid_label_rows': 0, 'dropped_empty_or_invalid': 0, 'dropped_duplicates': 76, 'clean_rows': 3372}, 'test': {'raw_rows': 308, 'missing_text_rows': 0, 'invalid_label_rows': 0, 'dropped_empty_or_invalid': 0, 'dropped_duplicates': 0, 'clean_rows': 308}}
- 总统（来源群体）分布（train）：{'Donald J. Trump': 1158, 'Barack Obama': 807, 'George W. Bush': 579, 'Joseph R. Biden': 329}

## 迁移数据集 QNLI

| 划分 | n | 类别分布 | 问题平均词数 | 回答平均词数 |
|---|---|---|---|---|
| train | 5100 | {'Entailment': 2550, 'Not Entailment': 2550} | 9.82 | 26.51 |
| val | 900 | {'Entailment': 450, 'Not Entailment': 450} | 9.76 | 26.47 |
| test | 5463 | {'Entailment': 2702, 'Not Entailment': 2761} | 10.04 | 27.59 |

- 抽样记录：{'full_clean_train_pool': 104743, 'used_train_pool': 6000, 'full_clean_test': 5463, 'used_test': 5463, 'max_train': 6000, 'max_test': 0}
- 清洗统计：{'train': {'raw_rows': 104743, 'missing_text_rows': 0, 'invalid_label_rows': 0, 'dropped_empty_or_invalid': 0, 'dropped_duplicates': 0, 'clean_rows': 104743}, 'test': {'raw_rows': 5463, 'missing_text_rows': 0, 'invalid_label_rows': 0, 'dropped_empty_or_invalid': 0, 'dropped_duplicates': 0, 'clean_rows': 5463}}

