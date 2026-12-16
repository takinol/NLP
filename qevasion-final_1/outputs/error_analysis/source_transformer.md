## 误判案例分析 · 源任务 QEvasion 测试集 · 模型 `transformer`

- 样本总数：308；错误样本：97（错误率 31.49%）；以下展示 5 条典型误判。
- 启发式标签仅用于辅助归类，论文中需结合原文语义说明具体原因（长而空泛/部分回答/隐式回答/主题转移/明确拒答/标签边界模糊/数据噪声）。

### 误判方向分布（Top 5）

| 真实 → 预测 | 数量 | 占错误比例 |
|---|---|---|
| Clear Reply → Ambivalent Reply | 43 | 44.3% |
| Ambivalent Reply → Clear Reply | 35 | 36.1% |
| Clear Non-Reply → Ambivalent Reply | 15 | 15.5% |
| Clear Non-Reply → Clear Reply | 3 | 3.1% |
| Ambivalent Reply → Clear Non-Reply | 1 | 1.0% |

### 典型误判样本

| # | ID | 真实标签 | 预测标签 | 置信度 | 回答词数 | 问题（截断，≤160 字符） | 回答（截断，≤320 字符） | 启发式提示 |
|---|---|---|---|---|---|---|---|---|
| 1 | qev_test_00113 | Clear Reply | Ambivalent Reply | 0.929 | 686 | Even after hearing that one of the major conclusions of the National Intelligence Estimate in April was that the Iraq war has fueled terror growth around the wo… | Do you want to start? Go ahead, please. [] I, of course, read the key judgments on the NIE. I agree with their conclusion that because of our successes against the leadership of Al Qaida, the enemy is becoming more diffuse and independent. I'm not surprised the enemy is exploiting the situation in Iraq and using it as… | 长回答(>673词)；高置信误判(疑似标注噪声或边界歧义) |
| 2 | qev_test_00138 | Ambivalent Reply | Clear Reply | 0.894 | 116 | Has the scandal damaged Hastert's credibility and effectiveness in maintaining party control in the midterm elections? | No, I think the Speaker's strong statements have made it clear to not only the party members but to the country that he wants to find out the facts. All of us want to find out the facts. I mean, this is disgusting behavior when a Member of Congress betrays the trust of the Congress and a family that sent a young page u… | 高置信误判(疑似标注噪声或边界歧义) |
| 3 | qev_test_00288 | Clear Non-Reply | Ambivalent Reply | 0.908 | 254 | What does President Kikwete think it says about America, that the country might elect a black President with African roots? | It seemed like there was a lot of excitement for me—wait a minute. [] Maybe I—maybe you missed it.Anyway, look, my attitude toward Congress is, look, see what works. PEPFAR is working. It is a balanced program. It is an ABC program: abstinence, be faithful, and condoms. It's a program that's been proven effective. And… | 高置信误判(疑似标注噪声或边界歧义) |
| 4 | qev_test_00094 | Clear Non-Reply | Clear Reply | 0.727 | 33 | Can you comment about your concerns that come out of it at all, about for the region? | No. Saying I'm not going to comment on the matter means I'm not going to comment on the matter. You're welcome to ask another question, if you'd like to, on a different subject. | 中等置信误判(需人工语义复核) |
| 5 | qev_test_00112 | Ambivalent Reply | Clear Non-Reply | 0.421 | 9 | Do you like them? | They may be a little too fancy for you. | 短回答(<27词) |

> 完整文本见同名 CSV；如需查看某条样本全文，可在 `predictions_test.csv` 中按 `id` 检索。
