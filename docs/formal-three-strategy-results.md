# Final Three-Strategy Formal Experiment

## Scope

This is the concise public report for `agentic-rl-three-strategy-v1`, the primary final result of Adaptive Rollout Engine. All values are transcribed from the local authoritative report and machine analysis under `runs/agentic-rl-three-strategy-v1/`. No new model, Sandbox, SWE-bench, or verifier execution was performed to publish this report.

The comparison covers 162 endpoint actions across three SWE-bench Pro tasks, three seeds, and three strategies. All nine controller units completed, all 27 task-strategy-seed combinations are covered, and the accepted suite contains no missing action, duplicate action, null reward, or unresolved infrastructure failure.

## Main Result

| Strategy | Success | Failure | Null | Success rate | Protocol calls | Model USD | Calls/success | USD/success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Root Uniform | 9 | 45 | 0 | 16.67% | 645 | 0.552901242 | 71.67 | 0.061433471 |
| Fixed Branching | 28 | 26 | 0 | 51.85% | 648 | 0.598286040 | 23.14 | **0.021367359** |
| Success-oriented Adaptive | **30** | 24 | 0 | **55.56%** | **641** | 0.647527098 | **21.37** | 0.021584237 |

Adaptive produced 21 more successes than Root with four fewer protocol calls and USD 0.094625856 more model cost. It produced two more successes than Fixed with seven fewer calls and USD 0.049241058 more model cost.

The Adaptive-versus-Fixed difference is small. With three tasks and three seeds, it is not evidence of statistical superiority. Fixed also has a slightly lower observed USD per success, so the experiment does not establish a dollar-efficiency advantage for Adaptive.

Task-seed pairs solved at least once: Root 4/9, Fixed 7/9, Adaptive 8/9.

![Verified successes and protocol cost](../evidence/agentic-rl-three-strategy-v1/strategy-results.svg)

## Task Breakdown

Task aliases are Element Web (`task-01`), Ansible (`task-02`), and Teleport (`task-03`). Calls and USD include task-attributed protocol prefix charges.

| Task | Root success/actions | Fixed success/actions | Adaptive success/actions | Root calls/USD | Fixed calls/USD | Adaptive calls/USD |
|---|---:|---:|---:|---:|---:|---:|
| Element Web | 1/18 | 12/18 | 10/14 | 216 / 0.144085542 | 216 / 0.212526636 | 176 / 0.184141632 |
| Ansible | 8/18 | 15/18 | 16/19 | 213 / 0.220949334 | 216 / 0.208287270 | 221 / 0.198137934 |
| Teleport | 0/18 | 1/18 | 4/21 | 216 / 0.187866366 | 216 / 0.177472134 | 244 / 0.265247532 |

Adaptive's gain over Fixed came from Ansible and Teleport. It allocated fewer actions to Element Web and produced two fewer Element Web successes. Its cost premium was concentrated on Teleport.

## Seed Breakdown

| Strategy | Seed | Success | Failure | Calls | Model USD |
|---|---:|---:|---:|---:|---:|
| Root | 20261015 | 5 | 13 | 216 | 0.185554404 |
| Root | 20261016 | 1 | 17 | 216 | 0.179441868 |
| Root | 20261017 | 3 | 15 | 213 | 0.187904970 |
| Fixed | 20261015 | 10 | 8 | 216 | 0.245048538 |
| Fixed | 20261016 | 9 | 9 | 216 | 0.147288966 |
| Fixed | 20261017 | 9 | 9 | 216 | 0.205948536 |
| Adaptive | 20261015 | 11 | 7 | 216 | 0.230006424 |
| Adaptive | 20261016 | 10 | 8 | 216 | 0.185025990 |
| Adaptive | 20261017 | 9 | 9 | 209 | 0.232494684 |

## Task-Seed Outcomes

Each cell is `success/actions`.

| Strategy | Seed | Element Web | Ansible | Teleport |
|---|---:|---:|---:|---:|
| Root | 20261015 | 1/6 | 4/6 | 0/6 |
| Root | 20261016 | 0/6 | 1/6 | 0/6 |
| Root | 20261017 | 0/6 | 3/6 | 0/6 |
| Fixed | 20261015 | 3/6 | 6/6 | 1/6 |
| Fixed | 20261016 | 5/6 | 4/6 | 0/6 |
| Fixed | 20261017 | 4/6 | 5/6 | 0/6 |
| Adaptive | 20261015 | 3/4 | 6/7 | 2/7 |
| Adaptive | 20261016 | 3/4 | 5/6 | 2/8 |
| Adaptive | 20261017 | 4/6 | 5/6 | 0/6 |

Adaptive is an 18-action cross-task controller, not six independently fixed actions in every task-seed cell. Its seed allocations were 4/7/7, 4/6/8, and 6/6/6. All task-seed cells are covered and the total remains 54 Adaptive actions.

## Physical And Protocol Resources

The comparison ledger charges the same measured prefix independently to Fixed and Adaptive. The real execution prepared it once per task-seed and reused it physically.

| Resource | Protocol-accounted | Physical |
|---|---:|---:|
| Model calls | 1,934 | **1,826** |
| Model cost USD | 1.798714380 | **1.713675972** |
| Input tokens | 40,946,877 | 39,468,773 |
| Output tokens | 1,917,899 | 1,823,094 |
| Sandbox estimate CNY | 1.879404473 | 1.776145314 |

The nine physical prefixes consumed 108 calls and USD 0.085038408. Reuse saved another 108 physical calls and USD 0.085038408 compared with separate Fixed and Adaptive preparation. The Sandbox numbers are reference-rate estimates rather than invoices. Image, template, and other-cloud costs were unavailable.

## Adaptive Selection

- Action types: 45 `BRANCH`, 9 `CONTINUE`.
- Task distribution: Element Web 14, Ansible 19, Teleport 21.
- Checkpoint distribution: Step 3 = 21, Step 7 = 15, Step 12 = 18.
- Seed action types: 14/4, 14/4, and 17/1 `BRANCH`/`CONTINUE`.
- Estimate source: `logistic_checkpoint_features`.
- Model: `posthoc-prefix-logistic-v1-full-r3-fixed`.
- `stop_on_success=false`; all Adaptive seeds completed 18 actions.

Checkpoint successes/selections:

| Task | Step 3 | Step 7 | Step 12 |
|---|---:|---:|---:|
| Element Web | 3/6 | 1/2 | 6/6 |
| Ansible | 4/7 | 6/6 | 6/6 |
| Teleport | 1/8 | 1/7 | 2/6 |

Predictions were state-dependent, including newly generated continuation states. However, every selected formal estimate retained `sample_count=0`, `successes=0`, and uncertainty `[0,1]`. This is evidence that checkpoint features and frontier state changed decisions; it is not evidence that online reward-frequency updating influenced the formal comparison.

## Experiment Configuration And Hashes

- Model: `deepseek/deepseek-flash`
- Sampling: temperature `0.7`, maximum output `8192`
- Sandbox provider: `alibaba-e2b`
- Checkpoint steps: `3`, `7`, `12`
- Maximum concurrent rollouts: `2`
- Root action budget: 12 calls, USD 0.03, 1,800 seconds
- Branch action budget: 10 calls, USD 0.025, 1,500 seconds
- Protocol SHA-256: `3c51fe1b45c53e1c73e2dfcf1f8e13e725b703dce27b35e26da7a902e72a8c85`
- Estimator SHA-256: `08b4a54cb0e7eaa27c8ec460120780760dc34df998cd69c7ca0b315851c21375`
- Checkpoint inventory SHA-256: `396843791b058d1f1ea886966bc8e3c1d5a9040e2a7cc9b11d434a7569fd9beb`
- Suite SHA-256: `aabfdc7f977a88e3dd706fe9bf73ab34f16b24ee1034d9c013621b0d0d9a6aa4`

Per-unit configuration and source-data hashes are in the [machine summary](../evidence/agentic-rl-three-strategy-v1/summary.json) and [archive index](../evidence/agentic-rl-three-strategy-v1/ARCHIVE_INDEX.md).

## Version Boundary

The formal 30/54 Adaptive result came from the controller before Commit `7bcf44a0d069c13086bfd3e3b0deb8c035435231`. Same-checkpoint sibling branches could both launch before the first reward returned. The reward was recorded, but could not affect a decision already in flight.

Commit `7bcf44a` serializes Adaptive branches per checkpoint while retaining concurrency across different checkpoints. Its local integration regression confirms that verified reward returns before rebranching, `sample_count` becomes `1`, the estimate source changes to `exact_checkpoint_budget_with_online_observation`, and the posterior enters controller scoring.

The post-fix controller was not rerun in a large real comparison. The regression and the formal experiment are separate evidence. The formal artifacts also do not embed an exact runtime Git SHA; they identify the pre-fix behavior and carry protocol, estimator, checkpoint inventory, suite, config, and source hashes. No exact experiment commit is inferred.

## Incidents And Admission

Startup incidents were preserved outside the accepted statistics: missing mirrored images, an Alpine Rust incompatibility, recoverable concurrent template creation, a stale Harbor-name collision, and a resume missing task-specific template revision configuration. The collision suite was archived and replaced with a clean namespace. The bad resume produced zero model calls and zero rewards; only that unstarted unit was reset.

Three provider request-boundary cost tails totaled USD 0.005650572. They were cost-only. There was no call, token, wall-time, non-cost, or hard USD 0.04 action overrun.

## Limitations

- Three tasks and three seeds provide descriptive evidence, not statistical superiority.
- Actions within tasks and checkpoints are dependent, not 162 independent task samples.
- Adaptive dynamically changed task action counts, so per-cell opportunities are not uniformly six.
- The estimator showed state-dependent selection but no effective formal online sample-count update before the scheduling fix.
- The logistic estimator is not proven broadly calibrated; offline analysis found tail overconfidence.
- Actual model cost excludes unavailable image-build, template-build, and other-cloud costs.
- No downstream RL policy was trained or evaluated with these rollouts.
- Historical five-strategy r3 evidence is a separate experiment and is not pooled here.

## Public Evidence

- Machine-readable result: `evidence/agentic-rl-three-strategy-v1/summary.json`
- Figure: `evidence/agentic-rl-three-strategy-v1/strategy-results.svg`
- Local raw-data index and checksums: `evidence/agentic-rl-three-strategy-v1/ARCHIVE_INDEX.md`
- Checksum list: `evidence/agentic-rl-three-strategy-v1/SHA256SUMS`
