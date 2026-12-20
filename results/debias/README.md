# 双向换位与留一领域校准 · Judge calibration

[主评测](../../README.md) · [English overview](../../README.en.md) · [CPU 脚本](../../debias.py) · [核验记录](checks.json)

这里复用两位裁判各自的 2,240 条原始 A/B logits。所有结果均在主评测之后计算，保留主评测原表。无需模型或显卡。在仓库根目录执行以下命令，第一条只核验，第二条重建本目录的七份数据文件。

```bash
python debias.py --check
python debias.py
```

## 成对决策 · Pair decisions

准确率以已回答的题目为分母。覆盖率以每个模型的 560 对建议为分母。各模型各做一次正向和一次反向比较，左侧候选固定为协议动作序号较小者，左右各有 280 个正例。这个定义允许比较两种展示顺序，避免用正例位置决定预测。

| 策略 / Policy | 1.5B 正确/作答 | 准确率 | 覆盖率 | 4B 正确/作答 | 准确率 | 覆盖率 |
|---|---:|---:|---:|---:|---:|---:|
| 左侧先列 / Left first | 308/560 | 55.00% | 100% | 443/560 | 79.11% | 100% |
| 右侧先列 / Right first | 323/560 | 57.68% | 100% | 433/560 | 77.32% | 100% |
| 两次选择一致才答 / Same choice in both orders | 197/323 | 60.99% | 57.68% | 373/430 | 86.74% | 76.79% |
| 双向分差均值 / Mean aligned margin | 335/560 | 59.82% | 100% | 442/560 | 78.93% | 100% |
| 逐项分差 / Difference of item scores | 297/560 | 53.04% | 100% | 373/560 | 66.61% | 100% |
| 两种分差策略一致才答 / Both margin methods agree | 215/358 | 60.06% | 63.93% | 333/411 | 81.02% | 73.39% |
| 逐项恰好一项通过 / Exactly one raw acceptance | 89/158 | 56.33% | 28.21% | 53/75 | 70.67% | 13.39% |

**换位均值**。记录左侧先列时的 A−B 分差和右侧先列时的 B−A 分差，取两者均值。这个步骤抵消恒定的字母位置偏好。**逐项分差**。逐条计算“符合”减“不符合”的 logit，再比较左侧与右侧建议的得分。两种方法都按正值选左、负值选右、零值弃答。本次两种模型均无分差为零的样本。

## 逐项判分 · Leave-one-domain-out item calibration

每个模型分别轮流留出一个完整领域。用其余四域的 896 条建议拟合一个阈值，其中正负例各 448 条。只在留出的 224 条建议上测量效果，正负例各 112 条。五折合并恰好覆盖每条建议一次。若单条“符合”减“不符合”的分差大于阈值则接受。候选阈值来自训练分数相邻值的中点、两端情况与零。优先最大化训练集平衡准确率，并列时先选离零最近者，再选较小者。

| 模型 / Model | 策略 / Rule | 正确 / Total | 准确率 | κ | 正确接受 TP | 误接受 FP | 误拒绝 FN | 正确拒绝 TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 原始 / Raw | 580/1,120 | 51.79% | 0.036 | 382 | 362 | 178 | 198 |
| 1.5B | 留一域 / Held-out | 569/1,120 | 50.80% | 0.016 | 242 | 233 | 318 | 327 |
| 4B | 原始 / Raw | 591/1,120 | 52.77% | 0.055 | 533 | 502 | 27 | 58 |
| 4B | 留一域 / Held-out | 687/1,120 | 61.34% | 0.227 | 292 | 165 | 268 | 395 |

4B 在五个留出领域都答对了更多题，总体多答对 96 条。误接受减少 337 条，误拒绝增加 241 条。1.5B 总体少答对 11 条。

**泄漏核查**。解析器只读取显示文本、场景哈希和 A/B 分数，先完成成对预测，再合并独立参考标签。将全部提示及对应分数随机重排后，预测完全相同。把留出域全部标签反转，该折拟合阈值和预测保持不变。每折核对训练和测试场景无交集。程序还验证原始成对及逐项计数与已发布主表相同。

## English

Both methods reuse the recorded logits. The left candidate always has the lower protocol index. Exactly half the pairs in every domain have the correct action on the left. The first two table rows use this label-independent order. Accuracy counts correct decisions among answered pairs. Coverage counts answered pairs among all 560.

For the swap method, average A minus B when left appears first and B minus A when it appears second. For the item method, compute the accept-minus-reject logit for each recommendation and subtract the right score from the left. Positive scores select left, negative scores select right and ties abstain. The 4B judge answered 442 pairs correctly at full coverage. Requiring agreement across both orders improved accuracy to 86.74% on 430 answered pairs.

Each model fits one item threshold on the other four domains (896 recommendations) and applies it to the held-out domain (224 recommendations). Classes are balanced. The cutoff maximizes training balanced accuracy, with ties resolved by distance to zero and then the lower threshold. This procedure corrected a net 96 items on 4B and lost 11 on 1.5B. On 4B it prevented 337 false accepts but introduced 241 false rejects.

Reordering all input rows preserved the predictions. Inverting the held-out labels preserved that fold’s threshold and predictions. The script checks disjoint case IDs, original count agreement and hashes before comparing all seven output files.

[Pair metrics](pair_metrics.csv) · [Item metrics](item_metrics.csv) · [Thresholds](thresholds.csv) · [Pair records](pairs.csv) · [Item records](items.csv) · [Summary](summary.json)
