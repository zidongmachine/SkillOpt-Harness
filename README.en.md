# SkillOpt-Harness

[中文说明](README.md) · [Design and scope (Chinese)](项目说明.md) · [Frozen manuals](manuals/locked.json) · [Predictions](results/predictions.csv) · [LoCoMo evaluation](locomo/README.md)

Can an agent improve its decisions by revising a short operating manual while preserving the actions it already gets right? This project tests that question through iterative editing, frozen-manual transfer and a separate audit of the judges.

## Frozen-manual transfer

On 1,120 held-out scenarios, the meta arm answered **24 more cases correctly on the 1.5B executor and eight fewer on the 4B executor** than the initial manual. The first Codex candidate scored highest on 4B. Removing the initial manual reduced 4B accuracy from 72.50% to 48.57%.

| Manual | Qwen2.5-1.5B correct | Accuracy | Qwen3-4B correct | Accuracy |
|---|---:|---:|---:|---:|
| Empty | 250 | 22.32% | 544 | 48.57% |
| Initial | 282 | 25.18% | 812 | 72.50% |
| One Codex edit | 295 | 26.34% | **822** | **73.39%** |
| One Qwen3 rewrite | 283 | 25.27% | 723 | 64.55% |
| Reflection | 301 | 26.88% | 810 | 72.32% |
| Rejection buffer | 304 | 27.14% | 806 | 71.96% |
| Buffer + meta | **306** | **27.32%** | 804 | 71.79% |

Against the initial manual, the meta arm corrected 99 cases and lost 75 on 1.5B. The difference was +2.14 percentage points with a paired 95% interval of [−0.18, +4.46]. On 4B, it corrected 53 and lost 61, for −0.71 points [−2.59, +1.16]. Both intervals include zero. Memory and evidence drove most of the 1.5B gains. On 4B, SQL rose from 161/224 to 166/224 while tool recovery fell from 168/224 to 159/224.

![Held-out accuracy by domain and model](figures/transfer.svg)

The [action-order study](rotation/README.md) compares four rotations of the eight options. With a fixed meta handbook, 4B accuracy rose from 804/1,120 to 820/1,120 after averaging aligned scores. Using a first-pass margin threshold of 1 required 1,198 calls for 812 correct answers.

The [LoCoMo and LongMemEval evaluation](locomo/README.md) tests long-context evidence selection. On 1,986 LoCoMo questions, reranking 96 candidates into 12 increased reference evidence coverage from 58.33% to 67.65% over direct BM25 top-12 retrieval. Reader input dropped by 84.22% relative to reading 96 passages. Results include selector input, a paired guide ablation and a blind Codex review of 120 questions.

## Do the judges favor one position?

The 560 pairs produced 1,120 comparisons after swapping the two candidates. The 4B judge scored 23.21 percentage points higher when the correct recommendation appeared second. When reviewing items individually, it accepted 533 of 560 correct recommendations and 502 of 560 obsolete ones.

| Judge | Pair accuracy | Correct first | Correct second | Swap agreement | Both correct | Item accuracy | Item κ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 56.34% | 39.64% | 73.04% | 57.68% | 35.18% | 51.79% | 0.036 |
| Qwen3-4B | 78.21% | 66.61% | 89.82% | 76.79% | 66.61% | 52.77% | 0.055 |

Swap agreement includes cases where both choices were wrong. The table reports Cohen’s κ against the protocol labels. Between judges, item agreement was 70.09% and κ was 0.171.

The separate [position and threshold analysis](results/debias/README.md) reuses archived logits. The 4B judge got 442/560 pairs right (78.93%) after averaging aligned margins. Requiring both orders to agree yielded 373/430 correct (86.74%) at 76.79% coverage. Learning a single item threshold on four other domains raised 4B accuracy from 52.77% to 61.34% and κ from 0.055 to 0.227. False accepts fell from 502 to 165 while false rejects rose from 27 to 268. The same procedure reduced 1.5B accuracy from 51.79% to 50.80%.

## Run the demo and verify the release

Use Python 3.12. The demo, tests and replay run on CPU without model weights.

```bash
python -m pip install -r requirements.txt
python demo.py --domain sql --arm meta --model big --index 114
python -m unittest discover -s tests -v
python replay.py
python debias.py --check
```

The demo shows three alternative edits, their validation gains, the promotion decision and one held-out prediction. Index 114 shows a correction. Try `--index 154` to see a regression. The Chinese-language domains are `sql`, `memory`, `context`, `tool` and `evidence`. Choose a test row with `--index 0` through `--index 223`. Replay checks prompt and output hashes, reconstructs the edit history and verifies the reported metrics from the archived scores.

## Validation trajectory

All three arms started at 116/480 (24.2%). The 450 candidate slots contained 420 distinct manuals. Of those slots, 41 won promotion, 29 gained overall but failed an intent check, 377 had no overall gain and three passed the gate but lost to another candidate.

| Strategy | Correct at round 10 | Gain in correct cases | Promotions | Blocked by intent checks |
|---|---:|---:|---:|---:|
| Reflection | 152/480 | 36 | 14 | 13 |
| Rejection buffer | 150/480 | 34 | 14 | 9 |
| Buffer + meta | 148/480 | 32 | 13 | 7 |

In [round one](results/rounds/01.json), a memory edit raised the score from 21 to 28. It lost two of the four previously correct cases that required asking for the effective date, so the parent survived. A tool edit clarified cache scope, freshness and verification. It raised the score from 26 to 32 without losing more than one case on any intent and won promotion.

![Validation counts over ten rounds](figures/search.svg)

## How the experiment works

1. **Freeze 2,240 scenarios.** Each domain contains 128 mining cases, 96 validation cases and 224 test cases. Each scenario mixes an active fact with an obsolete one. The splits use separate wording, templates and business names. Gold positions are balanced across eight displayed actions.
2. **Edit from observed feedback.** Codex writes three independent single-line changes per round using errors from Qwen2.5-1.5B-Instruct. The reflection arm receives the current feedback. The buffer arm also receives five recent unsuccessful proposals. The meta arm updates its editing instructions in rounds 4, 7 and 10 using the previous three rounds. All arms share the first proposals.
3. **Protect individual intents.** A candidate must increase the validation score. Each intent may lose at most one correct case from the parent and two from the initial manual. Ties favor shorter manuals and then earlier slots.
4. **Freeze before transfer.** Both local executors receive identical held-out scenarios and action orderings for seven manual variants. Qwen3-4B-Instruct-2507 also rewrites each manual once from the first mining feedback as a separate comparison.
5. **Audit the judges.** Each domain contributes 112 pairs of current and obsolete recommendations. Two judges independently compare both orders and evaluate each recommendation separately. Prompts omit the labels, editor identity and executor predictions.

## Evidence and reruns

| File | What it contains |
|---|---|
| [Protocols](protocols.py) and [scenarios](situations.py) | Action definitions, split-specific facts and ordering |
| [Configuration](config.json) and [search](search.py) | Edit limits, rejection buffer and validation gates |
| [Edits](edits/) and [round logs](results/rounds/) | Feedback, Codex proposals, parent manuals and decisions |
| [Trajectory](results/trajectory.csv) and [candidates](results/candidates.csv) | Every promotion and candidate outcome |
| [Transfer](results/transfer.csv) and [calibration](results/calibration.csv) | Domain results, paired differences and judge metrics |
| [Runtime](results/runtime.json) and [scores](results/scores.npz) | Inference metadata, hashes, logits and generated manuals |

To rerun inference, prepare local Hugging Face checkpoints on a CUDA device with BF16 support. Run `python replay.py` first to reconstruct the exact published prompts. The following commands rerun selected batches and compare predictions with the archive. Omit `--jobs` for every published batch assigned to a model.

```bash
python -m pip install -r requirements-gpu.txt
python local.py --role small --model /models/Qwen2.5-1.5B-Instruct --jobs seed
python local.py --role big --model /models/Qwen3-4B-Instruct-2507 --jobs test_big judge_big
python figures.py
```

Weights are loaded locally. New inference results go to `work/local/`. Figures are generated from the [published summary](results/summary.json).
