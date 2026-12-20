# CounterMem-RL

**How much did a write help a later query?**　[中文](README.md) · [Protocol](docs/protocol.md) · [Reproduction](docs/reproduce.md) · [Joint SQL evaluation](integration/README.md)

A user first selects dawn, then replaces it with dusk. Skip the first write and the replacement now targets an empty slot. Forcing the original UPDATE loses the answer. A policy that observes the empty slot can choose ADD and recover it. The estimated credit of the first write changes from **+0.975** to **−0.025**.

![Skipping the first action and either reusing the suffix or choosing again](figures/credit.svg)

The [simulator](countermem/engine.py) stores sets of event IDs for each user and field. Six operations cover add, update, delete, ignore, retrieve and merge. A counterfactual trajectory omits one action and leaves every message and query target unchanged. Replanning uses the same per-turn uniform draw on both trajectories.

## Run a trace

Python 3.11 or later can replay and independently verify the released trajectories with the standard library. NumPy enables additional vectorization and gradient tests.

```bash
python -X utf8 -m countermem
python -X utf8 -m countermem check
python -X utf8 -m unittest discover -s tests -v
```

In episode `test-0001`, two users share the same alert field. The last query for A should return events 1, 3 and 7. The default policy misses B's deletion at turn 5, then overwrites B's record at turn 6. Use `--episode test-0001 --policy hybrid_fixed_101` to inspect a different checkpoint. The checker recomputes **1,109,760 decisions** with ordinary Python sets.

## Results

OpenAI Codex authored [216 Chinese utterance templates and expert actions](countermem/expert.py). A deterministic generator expands each template into 60 project and field contexts, producing 12,960 distinct messages. Templates are split before expansion. There are 3,600 training, 480 development and 1,088 test episodes, with 8, 16 or 32 turns and 2, 4 or 8 slots. Each run evaluates 5,311 requests. Success requires an explicit retrieval and exact set equality.

![Exact retrieval by training objective and feature set](figures/benchmark.svg)

The primary comparison uses matched batches and five seeds. Hybrid features concatenate character n-grams with six frozen Qwen3-4B-Instruct-2507 action logits.

| Objective | Lexical | Hybrid | Hybrid, multiple items | Return per episode |
|---|---:|---:|---:|---:|
| Supervised | 28.33% | 53.70% | 39.46% | 2.447 |
| Policy gradient | 26.73% | 37.47% | 27.68% | 1.502 |
| Fixed suffix | 36.11% | **64.53%** | **49.46%** | **2.941** |
| Replan | 34.10% | 50.27% | 37.89% | 2.257 |

The frozen model alone reaches 62.06%. Hybrid fixed-suffix training improves over ordinary policy gradient by **27.06 percentage points**, positive for all five seeds. A paired episode bootstrap gives a 95% interval from 25.80 to 28.30 points. On 4,619 nonempty requests, hybrid fixed-suffix training scores 70.32% and the most recent candidate scores 56.98%. On 360 additional 48-turn episodes, hybrid fixed-suffix training reaches 61.23%.

[Seed results](results/metrics.csv) · [Paired intervals](results/paired.csv) · [By episode type](results/buckets.csv) · [Long episodes](results/stress.csv) · [Per-query records](results/reads_fixed.jsonl.gz)

## What changes when the suffix is recomputed?

We applied both interventions to identical greedy trajectories from the five hybrid fixed-suffix policies. **13,086 of 108,800 omissions** changed the return difference. A separate dynamic program integrated exact gradients on 204 episodes with four visits per slot. Across ten trained hybrid checkpoints, fixed-suffix credit had mean cosine similarity **0.99182** to the exact gradient and **12.22%** relative L2 error. Replanned credit had mean relative error 1.32 × 10⁻¹⁶.

[Paired interventions](results/interventions.csv) · [Gradient directions](results/directions.json) · [Three-turn example](countermem/gradient.py)

## Follow-up calibration

The [follow-up plan](calibration.json) initialized the scoring block to the frozen Qwen prior and compared three parameterizations. All four objectives selected a 0.1 lexical scale with regularized residuals on development returns. [Selections](results/calibration/selection.json) were saved before scoring the follow-up. Ordinary policy gradient and replanning both reached approximately 70.34% exact retrieval.

| Hybrid policy | Exact read | Delete recall | False delete attempts | False deletes clearing a live slot |
|---|---:|---:|---:|---:|
| Primary fixed | 64.53% | 55.04% | 210.2 | 197.6 |
| Calibrated fixed | 68.14% | 86.91% | 630.6 | 575.0 |
| Calibrated replan | 70.34% | 84.29% | 621.2 | 561.4 |

Counts are per-test-set means over five seeds, with 1,511 delete requests per run. The [independent revocation controller](countermem/storage.py) checks key-level and user-level isolation at 21,760 session prefixes and blocks 312,456 attempted writes after revocation.

[Calibration results](results/calibration/summary.csv) · [Revocation checks](results/storage.json) · [Scope](说明.md)
