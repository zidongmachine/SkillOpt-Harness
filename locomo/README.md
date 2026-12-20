# 从 96 段历史对话中选出 12 段证据

[逐题记录](results/scores.csv) · [配对区间](results/summary.json) · [冻结的操作手册](../results/context_meta.txt)

## 协议

1. 把 [LoCoMo](https://github.com/snap-research/locomo) 的 10 组对话按发言切分，附上日期和发言人。图片沿用数据集提供的文字描述。BM25 使用本对话平均文档长度、k1=1.2、b=0.75。
2. 将 96 段按相关度名次以步长 12 分成 12 组，每组含 8 个候选。各组内按题号确定性洗牌。冻结 Qwen2.5-1.5B 读取上下文手册并对每组八个单字母选项打分。使用组内 softmax 概率加上 `0.36/(1+rank/10)`，rank 从零开始。固定保留前 4 个词项匹配，其余 8 个名额按混合分数选取。
3. 以原始时间顺序把入选证据交给 Qwen3-4B，贪心生成最多 36 个 token。最近窗口、直读 12 和直读 96 都使用同一阅读指令。
4. 参考答案仅进入判分环节。Qwen2.5-1.5B 根据问题、参考和匿名回答逐项给出二元判分。每题随机排列“通过”和“拒绝”的字母位置，所有配置共享同一顺序。同时保留英数词项 F1 和参考证据覆盖率。
5. [LongMemEval Oracle](https://github.com/xiaowu0162/LongMemEval) 另按题目时间排序，比较最近 8 轮和最多 60 轮支持会话，各轮文本截取前 850 个字符。

| 方案 | 问题数 | 答案盲评通过率 | 词项 F1 | 证据覆盖 | 平均阅读 token | 平均选择 token |
|---|---:|---:|---:|---:|---:|---:|
| LoCoMo 最近 12 段 | 1,986 | 30.92% | 22.61% | 1.21% | 598 | 0 |
| BM25 前 12 段 | 1,986 | 60.02% | 43.86% | 58.33% | 642 | 0 |
| BM25 前 96 段 | 1,986 | 67.57% | 46.03% | 77.09% | 4,498 | 0 |
| 重排后 12 段 | 1,986 | 65.86% | 45.58% | 67.65% | 710 | 7,449 |
| LongMemEval 最近 8 轮 | 500 | 42.40% | 19.93% | 64.42% | 1,220 | 0 |
| LongMemEval 支持会话 | 500 | 65.80% | 38.93% | 99.97% | 3,146 | 0 |

阅读器相对直读 96 段的输入减少 84.22%。选择器另记 12 个提示的总输入。以题目计分，以原始对话为整簇重采样 5,000 次。筛选相对 BM25 前 12 段的差为 +5.84 个百分点，配对 95% 区间 [+4.62, +6.73]。

## 手册贡献

每组对话按固定随机种子抽 56 题，共 560 题。保持候选、顺序、重排策略、阅读器和判分器一致。空白手册通过率 64.46%，带手册 64.11%，差值 -0.36 个百分点。

## Codex 匿名复核

每组原始对话预抽 12 题。每题收集 BM25 前 12 段、前 96 段和重排 12 段三种答复。同一问题下的相同答案合并，打乱后仅展示问题、参考答案和待评答案。Codex 按语义与关键事实完整性逐条判分，写入离线记录后再对齐本地裁判结果。unique 按独立问答文本计，pooled 按三种配置的全部 360 个位置计。

| 样本 | 数量 | 本地通过 | Codex 通过 | 一致率 | κ |
|---|---:|---:|---:|---:|---:|
| short | 120 | 68.33% | 48.33% | 56.67% | 0.144 |
| wide | 120 | 70.83% | 52.50% | 55.00% | 0.081 |
| select | 120 | 70.83% | 54.17% | 60.00% | 0.171 |
| unique | 218 | 71.56% | 45.87% | 55.96% | 0.150 |
| pooled | 360 | 70.00% | 51.67% | 57.22% | 0.133 |

[抽样协议](results/audit_sample.json) · [匿名顺序和内容指纹](results/audit_index.json) · [盲审判定](results/audit_labels.json) · [交叉表](results/audit.json)

## 复现

```bash
python locomo/trial.py verify
python locomo/audit.py verify
python locomo/trial.py all --locomo /path/to/locomo10.json --long /path/to/longmemeval_oracle.json --guide results/context_meta.txt --big /path/to/Qwen3-4B-Instruct-2507 --small /path/to/Qwen2.5-1.5B-Instruct
```

## English

The fixed context skill is applied to rerank 96 BM25 candidates. An eight-way local scorer compares 12 shuffled groups. The selected 12 passages are shown to the same 4B reader as the baselines. The table reports accuracy from a blind pointwise judge, word overlap F1, evidence coverage, and average input tokens split by reader and selector. The matched 560-question control changes only the guide. Uncertainty is estimated by resampling entire conversations.

An additional blind Codex review of 120 sampled questions covers 218 unique question-answer combinations. Outputs with identical text on the same item share a decision. Both judgements use the same reference answer.
