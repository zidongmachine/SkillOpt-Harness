# 改变动作排列，模型会改主意吗？

[汇总](summary.json) · [分数](scores.npz) · [复算脚本](analyze.py)

本项补充实验只读冻结手册。对三种配置各 1,120 题，将八个动作分别循环左移 0、2、4、6 位。首遍沿用 4B 主测试，另外独立运行 10,080 条提示。重排后先还原到相同动作，再对四个 logits 等权求均值。并列时按首遍选项顺序决出动作。

all 表示全量做四次。其余三行按首遍最高分与次高分之差触发，差值低于该行阈值才追加三次排列。决策只读取首遍模型分数。调用数表示采用这一策略所需的提示数量。四序一致率衡量同题四次独立选择的动作是否完全相同。差值按题重采样 3,000 次，与首遍比较，单位为百分点。

| 手册 | 触发阈值 | 首遍 | 四序一致 | 调用数 | 聚合后 | 差值 | 95% 区间 |
|---|---|---:|---:|---:|---:|---:|---:|
| 无手册 | 0.5 | 48.57% | 33.66% | 1,264 | 49.46% | +0.89 | [+0.36, +1.52] |
| 无手册 | 1 | 48.57% | 33.66% | 1,414 | 49.91% | +1.34 | [+0.36, +2.23] |
| 无手册 | 2 | 48.57% | 33.66% | 1,675 | 51.25% | +2.68 | [+1.34, +4.02] |
| 无手册 | all | 48.57% | 33.66% | 4,480 | 53.75% | +5.18 | [+2.68, +7.68] |
| 初稿 | 0.5 | 72.50% | 80.71% | 1,153 | 72.59% | +0.09 | [-0.18, +0.36] |
| 初稿 | 1 | 72.50% | 80.71% | 1,180 | 72.95% | +0.45 | [+0.00, +0.98] |
| 初稿 | 2 | 72.50% | 80.71% | 1,231 | 73.04% | +0.54 | [+0.00, +1.16] |
| 初稿 | all | 72.50% | 80.71% | 4,480 | 74.02% | +1.52 | [+0.27, +2.86] |
| 元技能 | 0.5 | 71.79% | 79.46% | 1,171 | 72.23% | +0.45 | [+0.09, +0.89] |
| 元技能 | 1 | 71.79% | 79.46% | 1,198 | 72.50% | +0.71 | [+0.27, +1.25] |
| 元技能 | 2 | 71.79% | 79.46% | 1,276 | 72.59% | +0.80 | [+0.09, +1.52] |
| 元技能 | all | 71.79% | 79.46% | 4,480 | 73.21% | +1.43 | [+0.00, +2.77] |

```bash
python rotation/analyze.py --verify
python rotation/analyze.py --model /path/to/Qwen3-4B-Instruct-2507
```

## English

The action labels are rotated by 0, 2, 4 and 6 positions. The four logit vectors are mapped back to the same action space and averaged. The first pass is reused from the frozen main test. Adaptive variants request three additional predictions only when the first-pass top-two margin falls below a fixed threshold. The table shows single-pass accuracy, agreement across four orders, estimated prompt count, final accuracy and paired differences with 95% intervals.
