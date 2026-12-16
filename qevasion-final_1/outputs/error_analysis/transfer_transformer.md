## 误判案例分析 · 迁移任务适配训练模型测试集 · 模型 `transformer`

- 样本总数：5463；错误样本：817（错误率 14.96%）；以下展示 5 条典型误判。
- 启发式标签仅用于辅助归类，论文中需结合原文语义说明具体原因（长而空泛/部分回答/隐式回答/主题转移/明确拒答/标签边界模糊/数据噪声）。

### 误判方向分布（Top 5）

| 真实 → 预测 | 数量 | 占错误比例 |
|---|---|---|
| Not Entailment → Entailment | 479 | 58.6% |
| Entailment → Not Entailment | 338 | 41.4% |

### 典型误判样本

| # | ID | 真实标签 | 预测标签 | 置信度 | 回答词数 | 问题（截断，≤160 字符） | 回答（截断，≤320 字符） | 启发式提示 |
|---|---|---|---|---|---|---|---|---|
| 1 | qnli_test_00476 | Not Entailment | Entailment | 0.992 | 11 | What did Luther begin to experience in 1536? | In December 1544, he began to feel the effects of angina. | 短回答(<13词)；高置信误判(疑似标注噪声或边界歧义) |
| 2 | qnli_test_05025 | Entailment | Not Entailment | 0.995 | 30 | When did the accident occur? | In the fall of 1937, after midnight one night, Tesla left the Hotel New Yorker to make his regular commute to the cathedral and the library to feed the pigeons. | 高置信误判(疑似标注噪声或边界歧义) |
| 3 | qnli_test_02090 | Not Entailment | Entailment | 0.992 | 29 | When did rapid warming begin and help vegetation? | As northwest Europe slowly began to warm up from 22,000 years ago onward, frozen subsoil and expanded alpine glaciers began to thaw and fall-winter snow covers melted in spring. | 高置信误判(疑似标注噪声或边界歧义) |
| 4 | qnli_test_02465 | Entailment | Not Entailment | 0.994 | 22 | Who besides the british colonized Africa? | He states that maps "contributed to empire by promoting, assisting, and legitimizing the extension of French and British power into West Africa". | 高置信误判(疑似标注噪声或边界歧义) |
| 5 | qnli_test_03841 | Not Entailment | Entailment | 0.992 | 16 | What device is used to treat various conditions such as carbon monoxide poisoning? | Carbon monoxide poisoning, gas gangrene, and decompression sickness (the 'bends') are sometimes treated using these devices. | 高置信误判(疑似标注噪声或边界歧义) |

> 完整文本见同名 CSV；如需查看某条样本全文，可在 `predictions_test.csv` 中按 `id` 检索。
