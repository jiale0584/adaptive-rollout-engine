# Sampling 003 30-Call Canary

## Objective

Sampling 003 is an independent, versioned prefix-value experiment prompted by the Sampling 002 zero-reward diagnosis. It reuses the six immutable Element and Flipt checkpoints at steps 3, 7, and 12, but samples new continuations under a 30-call suffix policy. Sampling 002 configurations, records, and labels remain unchanged. The two earlier Step 7 budget-diagnostic trajectories are not part of this dataset.

## Protocol

The committed configuration is `configs/sampling-003-canary.json` and the experiment ID is `prefix-values-sampling-003`.

- Model: `deepseek/deepseek-flash`
- Sampling: temperature `0.7`, maximum output `8,192` tokens per request
- Suffix calls: at most 30 after checkpoint restore
- Suffix model cost: `$0.028` pre-request soft limit per branch
- Wall time: 1,800 seconds per branch
- Continuations: exactly one per checkpoint, six total
- Retries: one attempt, so no automatic paid rollout retry
- Collection stop lines: `$0.20` observed model cost and 14,400 observed wall seconds
- Sandbox: Alibaba Agent Sandbox through Harbor

The output-token ceiling implies a theoretical maximum of 245,760 output tokens per 30-call suffix. The Agent does not expose a separate aggregate input-token limiter; input and cached-input tokens are fully metered, while calls, elapsed time, and model cost bound execution. `remaining_cost_usd` is a soft pre-request limit, so a final request can overshoot it. The stricter `$0.028` limit from the prior diagnostic was retained instead of using the allowed `$0.04` per-branch ceiling.

Dry-run validation found six unique, ready checkpoint states and no missing checkpoint. Configured suffix cost was `$0.168`; the two shared Phase A prefixes cost `$0.011401278` when deduplicated, for a configured budget-matched total of `$0.179401278` before possible final-request overshoot.

## Results

All six continuations completed with valid rollout artifacts and pristine regrades. Every final Patch was non-empty, every recorded Patch hash matched the Harbor artifact, and all six pristine regrades returned `1.0`. There were no infrastructure failures or retries.

| Task | Step | Reward | Outcome | Calls | Input | Cached | Output | First edit | Suffix cost | Patch bytes |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Element | 3 | 1.0 | Budget-truncated success | 30 | 998,338 | 965,888 | 19,655 | 19 | `$0.019558164` | 10,029 |
| Element | 7 | 1.0 | Budget-truncated success | 30 | 997,295 | 973,952 | 25,125 | 14 | `$0.021498306` | 9,866 |
| Element | 12 | 1.0 | Budget-truncated success | 30 | 1,397,871 | 1,369,984 | 25,008 | 22 | `$0.023297802` | 9,079 |
| Flipt | 3 | 1.0 | Budget-truncated success | 30 | 750,411 | 727,040 | 11,065 | 21 | `$0.012325770` | 6,223 |
| Flipt | 7 | 1.0 | Budget-truncated success | 29 | 928,157 | 896,128 | 11,430 | 22 | `$0.028701468` | 24,983 |
| Flipt | 12 | 1.0 | Budget-truncated success | 29 | 970,403 | 955,008 | 15,304 | 14 | `$0.028713348` | 9,070 |
| **Total** | | **6/6** | | **178** | **6,042,475** | **5,888,000** | **107,587** | | **`$0.134094858`** | **69,250** |

The first-edit position is the first suffix checkpoint with a non-empty Git status or staged/unstaged diff. Sampling 003 now records this as `first_effective_modification`, with both absolute and suffix call positions. All six values were checked against the persisted per-step Git checkpoints.

Element branches reached the exact 30-call limit. Flipt Steps 7 and 12 crossed the soft cost limit after call 29; their suffix costs remained below the external `$0.04` ceiling. Flipt Step 3 reached 30 calls. All six ended with `LimitsExceeded`, so none is a natural terminal success even though every persisted Patch passed. The result is correctly classified as six `budget_truncated_patch_success` outcomes.

## Cost Accounting

The only new model spend in this run is the six suffixes: `$0.134094858`. Shared-prefix model cost is a previously paid, reusable cost and is reported separately:

- Element shared prefix through Step 12: `$0.004237782`
- Flipt shared prefix through Step 12: `$0.007163496`
- Deduplicated shared-prefix total: `$0.011401278`
- Budget-matched prefix plus new suffix total: `$0.145496136`

Summing a prefix separately for every checkpoint would double count nested states from the same source trajectory and is not used as experiment spend. Individual checkpoint records still retain their checkpoint-local prefix usage for value-conditioning and method comparison.

Rollout wall time totaled 2,188.78 seconds, pristine regrade wall time totaled 985.16 seconds, and checkpoint restore time totaled 5.77 seconds. Rollout plus regrade sandbox time was 3,173.95 seconds, approximately `CNY 0.206` at the published `CNY 0.234/hour` reference rate. Actual provider billing, template storage, registry, and network charges remain unavailable.

## Artifacts

Dataset files:

- `datasets/prefix-values-sampling-003/dataset_manifest.json`
- `datasets/prefix-values-sampling-003/continuations.jsonl`
- `datasets/prefix-values-sampling-003/checkpoint_values.jsonl`
- `datasets/prefix-values-sampling-003/runs/`

Harbor job names provide the stable trajectory and Patch roots:

| Task | Step | Harbor rollout job | Patch SHA-256 |
|---|---:|---|---|
| Element | 3 | `prefix-values-sampling-003-d99b487200-step-0003-branch-000` | `58cd121e0fcc6b5fba4fb9ef73cf9061b56ba4f5cd80f17ddc73e1c8e556f099` |
| Element | 7 | `prefix-values-sampling-003-d99b487200-step-0007-branch-000` | `c5af61dfd18843d80be6e15dd131ebf6eee2978feaf62fc52ebcf30ae87e229a` |
| Element | 12 | `prefix-values-sampling-003-d99b487200-step-0012-branch-000` | `e19317fb5c5ae22475a9046aa5cc48b9b167c198542baccac89a798897d69015` |
| Flipt | 3 | `prefix-values-sampling-003-40e5b41942-step-0003-branch-000` | `7232accd78e94e2647a6cd502bd1ad9a7b84f2a0d9e21b014603ba26bdc876a0` |
| Flipt | 7 | `prefix-values-sampling-003-40e5b41942-step-0007-branch-000` | `8342914b0eefbac8aa2446500353e1c842c8121db516c6ff7ad1fd24e9f29eb0` |
| Flipt | 12 | `prefix-values-sampling-003-40e5b41942-step-0012-branch-000` | `d9223948b3706c54bda4aacf0032da519027e02d9699a9df497e2c3c67bd6b27` |

Each rollout job contains `agent/trajectory.json`, `agent/model.patch`, all suffix checkpoints, and `agent/checkpoint-phase.json`. The corresponding pristine job appends `-regrade` to the rollout job name. Large datasets and Harbor jobs remain local according to the repository artifact policy.

## Sampling 002 Comparison

| Task | Step | 15-call reward/calls/cost | 30-call reward/calls/cost | New first edit |
|---|---:|---|---|---:|
| Element | 3 | `0 / 15 / $0.020953836` | `1 / 30 / $0.019558164` | 19 |
| Element | 7 | `0 / 15 / $0.013074348` | `1 / 30 / $0.021498306` | 14 |
| Element | 12 | `0 / 12 / $0.022397892` | `1 / 30 / $0.023297802` | 22 |
| Flipt | 3 | `0 / 15 / $0.012586968` | `1 / 30 / $0.012325770` | 21 |
| Flipt | 7 | `0 / 15 / $0.013294380` | `1 / 29 / $0.028701468` | 22 |
| Flipt | 12 | `0 / 15 / $0.015594396` | `1 / 29 / $0.028713348` | 14 |

Four of six new continuations made their first effective edit after call 15. The other two first edited at call 14, demonstrating rollout randomness rather than a deterministic edit threshold. Combined with the earlier Step 7 diagnostics at calls 17 and 19, this supports the narrower conclusion that 15 calls materially truncate implementation opportunities for these tasks.

The runs are not a same-budget controlled comparison. They are independent stochastic samples under different call and cost policies, and Sampling 003 also declares an explicit output-token cap. The observed shift from `0/6` to `6/6` cannot establish that adaptive allocation outperforms the original policy or estimate a causal budget effect.

## Value Signal And Expansion

Sampling 003 is operationally valid but statistically degenerate: every checkpoint has one positive label, so the reward distribution is all one rather than mixed. Each checkpoint estimate is `1/1`; its Wilson 95% interval is approximately `[0.207, 1.000]`. Pooling six heterogeneous checkpoints would be descriptively `6/6` but is not a checkpoint-value estimator.

The minimum useful next replication is two additional continuations per checkpoint, 12 total, producing `n=3` per cell. That can reveal stochastic failures but remains too small for stable probability estimates. At the observed mean suffix cost of `$0.022349143`, expected new model spend is about `$0.268`; the configured soft-limit ceiling would be `$0.336` before final-request overshoot.

A preferable first within-checkpoint estimate is four additional continuations per checkpoint, 24 total, producing `n=5` per cell. Expected suffix spend is about `$0.536`, with a configured soft-limit ceiling of `$0.672`. Even `5/5` would have a Wilson lower bound of only about `0.566`, so this is still a pilot rather than a reliable value estimate.

Cross-task generalization cannot be assessed with two tasks regardless of replication. A minimal heterogeneous pilot should add at least four independently selected tasks, use the same three checkpoint depths, and collect three continuations per checkpoint: 36 new-task suffixes, expected at roughly `$0.805` at the current mean, plus separately reported Phase A prefix costs. Bringing the existing six cells to `n=3` at the same time would require 48 total new suffixes and roughly `$1.073` expected suffix spend.

Do not train an Estimator from the current all-positive labels. The next paid phase should be staged: first add 12 continuations across the existing six cells, inspect whether any within-cell failures appear, then decide whether to proceed to `n=5` and the cross-task pilot. No Controller work is justified yet.

## Completion State

Six and only six new continuations were run. No Estimator or Controller was trained or implemented. Alibaba reported zero active sandboxes after collection; reusable templates and mirrored images were retained.

Sampling 004 subsequently reconstructed and regraded exact stop-time Patches from these trajectories and collected an independent 20-call sample. The budget-sensitivity results are documented in `docs/sampling-004-budget-sensitivity.md`; Sampling 003 records remain unchanged.
