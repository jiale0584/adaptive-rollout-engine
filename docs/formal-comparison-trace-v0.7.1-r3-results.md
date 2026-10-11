# TRACE v0.7.1-r3 Formal Offline Comparison

Status: `completed_audited_offline_report`

Date: 2026-10-11

This is the authoritative formal report for the admissible `expanded-comparison-trace-v0.7.1-r3` evidence. It reports inference-time rollout sampling and exploration. It does not report policy training, RL parameter updates, or downstream learning gains, and it does not establish that any strategy is superior.

## Executive Result

Of the 135 v0.7.1-r3 strategy-seed configurations, 120 completed and passed strict admission. They form the complete crossed comparison over 22 SWE-bench Pro tasks from 10 repositories, three predeclared seeds, and five strategies. This is not a complete comparison over the planned combined 28-task scope. The 66 matched task-seed blocks contain 1,980 admitted actions: 426 successes and 1,554 valid task failures, yielding 174 grouped success-failure pairs.

Success-oriented Adaptive produced the most successful actions, 122, followed by Fixed Branching at 119. Root Uniform produced the most grouped pairs, 71, and the highest pair efficiency under both protocol USD and protocol-call accounting. TRACE produced 57 successes and 27 pairs; Cost-aware produced 73 successes and 37 pairs. Cost-aware's observed reward exceeded Root's with both bootstrap intervals excluding zero, but no post-hoc repository sign result survived Holm correction and neither contrastive strategy established general superiority over the requested baselines. These are offline allocation results, not measurements of policy learning.

![Reward and grouped success-failure pairs by strategy](../evidence/expanded-comparison-trace-v0.7.1-r3/charts/reward_pairs.svg)

![Grouped pair efficiency under protocol accounting](../evidence/expanded-comparison-trace-v0.7.1-r3/charts/pair_efficiency.svg)

## Problem And Motivation

A single coding-agent completion answers whether one trajectory solved a task. Rollout-allocation research asks a different question: given a fixed calls, tokens, wall-time, and model-cost envelope, where should additional attempts begin? The available choices include a pristine root, independent continuations from prepared state, and prefixes discovered inside completed trajectories. A useful runtime must make those choices without seeing future rewards, preserve the exact state from which each continuation starts, and distinguish valid task failure from infrastructure failure.

For agentic RL data collection, mixed outcomes from the same conditional state can be useful. This study therefore reports both binary reward and a grouped success-failure-pair proxy. The proxy measures available outcome contrast; it does not measure gradient quality, policy improvement, or the value of a trained model.

## Architecture And Execution Chain

The execution chain was:

```text
frozen v0.7 protocol + v0.7.1 infrastructure amendment
    -> reward-blind task suites and three seeds
    -> checkpoint preparation and hash-bound materialization
    -> multisuite coordinator and atomic ledgers
    -> strategy controller
    -> ROOT, BRANCH, or two-stage root/prefix action
    -> Harbor on Alibaba Agent Sandbox
    -> trajectory, canonical patch, usage, and checkpoint artifacts
    -> fresh repository normalization and pristine patch regrade
    -> strict unit validation and admission
    -> task-clustered offline analysis
```

All strategies used DeepSeek Flash with temperature `0.7` and `max_tokens=8192`, the same task verifier, finite retry rules, at most two concurrent rollouts per configuration, and the same result admission path. Calls, USD, wall time, input tokens, and output tokens were reserved before dispatch and settled from actual observations. The model worktree was not accepted as the final label source: the exported patch had to replay and receive a numeric reward in a fresh task environment.

For implementation and trust-boundary detail, see [Architecture Overview](architecture-overview.md).

## Stateful Branching

Prepared checkpoints contain repository state, untracked files, conversation state, consumed model budget, task identity, and file hashes. `BRANCH` restores one of these states independently in a fresh sandbox; the original prefix is not rerun. A normal controller `CONTINUE` is legal only from the final checkpoint produced by a completed unsuccessful segment. Decisions never receive an in-flight or future reward.

The formal two-stage contrastive arms use a narrower flow. They first execute fresh roots, extract valid internal checkpoint occurrences from each completed root trajectory, retain the root's terminal reward as the matched factual suffix, and then launch independent branches from selected occurrences. Equal checkpoint fingerprints do not merge occurrences: contrast remains local to the exact root/prefix lineage.

## Five Frozen Strategies

The five definitions below are the frozen v0.7 definitions actually compared.

1. **Root Uniform Sampling (`root_uniform`)**: six full root actions per task-seed block, each starting from the pristine task. It uses no value estimate and performs no reward-dependent reallocation.
2. **Fixed Branching (`fixed_branching`)**: two independent branches from each prepared Step 3, Step 7, and Step 12 checkpoint per task-seed block. Its six-action plan is fixed before outcomes and does not adapt to reward.
3. **Success-oriented Adaptive (`success_oriented_adaptive`)**: six checkpoint actions selected online from legal prepared and generated checkpoint candidates. Its score is posterior success probability plus uncertainty, cold-start, checkpoint-readiness, and continuation bonuses, minus an expected model-cost penalty. `stop_on_success` was false, so a success did not end the formal plan.
4. **TRACE Contrastive (`trace_contrastive`)**: TRACE's two-stage root/prefix contrast objective. Stage one allocates two root trajectories to each task in a task-seed block. Stage two assigns that task-local root group `m_i * 2 = 4` continuation actions among factual-reward prefix occurrences, using `U_root(p,m) = 1 - p^m - (1-p)^m` and `U_prefix(p,r,k) = 1 - [r p + (1-r)(1-p)]^k`. It does not stop after success.
5. **Cost-aware Contrastive (`cost_aware_contrastive`)**: the same two-stage contrast objective and local-budget rule, but prefix allocation also checks expected calls, model USD, input/output tokens, checkpoint creation/restore time, sandbox time, and verifier time. Shared prefix creation is a sunk cost and is not recounted as marginal branch cost. Deterministic lower-cost tie-breaking applies when utilities tie.

Root actions had a 12-call, USD 0.03, 1,800-second envelope. Checkpoint actions had a 10-call, USD 0.025, 1,500-second envelope. Every admitted task-strategy-seed observation contains six actions.

## TRACE Two-Stage Semantics

The root barrier completed before any prefix allocation. Each admitted task-seed block received two root actions, so the two contrastive strategies each executed 132 roots and 264 prefix branches. Prefix extraction ran at every model call in a root trajectory. The local expansion budget was `m_i * 2 = 4` per task-seed root group and could not move between task roots; a group with no eligible prefix would have fallen back to same-task pristine roots. No fallback root action was needed in the admitted r3 set.

TRACE uses two reward kinds and keeps them separate:

- `matched_terminal_factual_suffix` is the completed root trajectory's terminal reward attached to each extracted occurrence from that trajectory.
- `verified_endpoint_reward` is the pristine-regrade result of a new branch from that occurrence.

The stage-two solver recorded `marginal_greedy` for all 66 local task-seed allocations in each contrastive arm because the generated occurrence spaces exceeded the exact-enumeration bound. Exact enumeration remains the implementation for bounded small action spaces; it should not be described as the solver used for these r3 prefix spaces.

## Cost-Aware Implementation And Actual Behavior

The Cost-aware implementation forms an `IncrementalActionCost` for each candidate, enforces multidimensional feasibility, requires the complete local action budget, and then maximizes the TRACE flip utility. Expected costs guide allocation; actual resources are still settled by the common runtime.

In r3, however, all 1,443 Cost-aware extracted prefix estimates used the same unseen-state probability, `4/9`, and the same expected incremental model cost, USD `0.0091977570625`. The protocol also supplied the same restored-prefix resource envelope to every candidate. Cost-aware therefore had no heterogeneous estimated candidate costs with which to differentiate prefixes. Its cost constraints and deterministic tie-breaking executed, but its within-block behavior was effectively homogeneous-cost contrast allocation, not evidence that a learned cost model selected cheaper states.

Actual reward signal still entered through the factual root suffix. TRACE's 132 root actions produced 15 successes and 117 failures; its 264 selected prefix branches produced 42 successes and 222 failures. Cost-aware's roots produced 24 successes and 108 failures; its prefix branches produced 49 successes and 215 failures. Cost-aware allocated its prefix actions across 17 selected successful-root trajectories and 49 selected failed-root trajectories, taking one occurrence at each extracted depth 1 through 4 for each selected trajectory. TRACE allocated across 10 successful-root and 56 failed-root trajectories in the same depth pattern. The arms saw different realized roots, so these counts are descriptive rather than a controlled decomposition of the cost term.

## Estimator Audit: Exactly 5/12 And 4/9

The estimator inputs were two hash-pinned development datasets, restricted to the four-task development allowlist. Together they contain exactly 12 completed formal continuations: 5 successes and 7 failures. The `ConstantPredictor` therefore records the raw development prevalence:

```text
constant baseline = 5 / 12 = 0.4166666667
```

Every generated r3 evaluation checkpoint was an unseen task/fingerprint cell. There were no exact-checkpoint or cross-budget matches, so all formal evaluation estimates used `global_constant_cold_start`. With prior strength 2 and the implementation's Jeffreys half-counts:

```text
alpha = 0.5 + (5/12) * 2 = 4/3
beta  = 0.5 + (7/12) * 2 = 5/3
cold-start mean = alpha / (alpha + beta) = 4/9 = 0.4444444444
```

All 1,436 TRACE and all 1,443 Cost-aware extracted-prefix estimates in admitted results record that `4/9` probability. The distinction is important: `5/12` is the raw frozen-data constant, while `4/9` is the Beta-smoothed probability supplied to unseen r3 states. Success-oriented Adaptive also operated on unseen evaluation states, so the formal run does not demonstrate task- or checkpoint-specific estimator differentiation, calibration, or ranking.

The actual TRACE signal was consequently the observed factual root reward combined with this constant prior. At `p=4/9`, a one-branch flip utility is `4/9` after a factual failure and `5/9` after a factual success. Root outcomes therefore changed prefix utility even though estimator probabilities did not vary by state. No evaluation reward trained estimator parameters.

## Protocol, Admission, And Exclusions

The original v0.7 protocol reward-blind selected 27 tasks in nine suites. The frozen v0.7.1 amendment excluded two ProtonMail WebClients tasks without replacement after repeated pre-model startup failures: their Alpine images could not load the required `pydantic_core` native module. No ProtonMail rollout reward was observed. That amendment left a 25-task intended execution set and 135 strategy-seed identities.

Strict admission then required exact identity and hashes, expected task/action distributions, the correct execution mode, 18 completed actions for a three-task configuration or 12 for an amended two-task configuration, zero unresolved infrastructure failures, and reconstructed usage within all hard dimensions. A process exit code alone was insufficient.

Suite `v0.7-b04` failed this gate. A tracked Tutanota symlink, `app-android/app/src/main/assets/tutanota`, lost a trailing slash during image construction. The execution patch validly represented a Git `120000` symlink change, but the fresh regrade image already contained the same drift, so replay could not establish a trustworthy label. Root, Fixed, and Adaptive units ended with invalid completed-action counts; TRACE and Cost-aware root stages could not complete committed allocations. All 15 b04 strategy-seed configurations were therefore excluded as one complete comparability block, not converted to reward zero and not selectively retained.

The b04 ledger preserves 1,941 known calls, USD `1.330888986`, 60,065.472 accounted seconds, 108,179,448 input tokens, and 8,612,153 output tokens outside the admitted comparison. The final r3 analysis includes the remaining eight suites, 22 tasks, and 120 configurations. Within the admitted set, infrastructure and strict-validation checks passed; valid unsuccessful regrades are the 1,554 failures reported as task outcomes.

## Units And Accounting

- **Task**: the cluster used by the frozen protocol's primary analysis. There are 22 admitted tasks, nested within 10 repositories; tasks from the same repository are not assumed independent in the added repository-level sensitivity analysis.
- **Seed**: one of `20261009`, `20261010`, and `20261011`. The provider interface records the seed but does not guarantee deterministic DeepSeek sampling.
- **Task-seed block**: one task under one seed, matched across all five strategies. There are `22 * 3 = 66` blocks.
- **Configuration**: one strategy and seed over a suite's two or three tasks. There are 120 admitted configurations.
- **Action**: one admitted top-level root or continuation observation. There are six per task-strategy-seed cell, 396 per strategy, and 1,980 total.
- **Reward**: a binary pristine-regrade result for an admitted action. Reward sum equals successful-action count; it is not a task-level accuracy estimate.
- **Action usage**: incremental calls and USD on the 1,980 admitted observations.
- **Protocol usage**: action usage plus one prepared task-seed prefix charged to each Fixed and Adaptive strategy. Root and both two-stage arms create or pay for their root trajectories in their own actions.
- **Physical deduplicated usage**: action usage plus each of the 66 actually prepared task-seed prefixes once, because each prepared asset was physically reused by Fixed and Adaptive.

Across all strategies, action usage was 20,872 calls and USD `12.272782191`; protocol usage was 22,456 calls and USD `13.163329989`. The 66 unique prepared prefixes added 792 calls and USD `0.445273899`, making physical deduplicated usage 21,664 calls and USD `12.718056090`. Protocol totals intentionally charge those shared assets to both consumers and must not be mistaken for the physical bill.

Sandbox cost is reported separately as a CNY reference-rate estimate, never combined with USD. The physical deduplicated estimate is CNY `20.3937528855` at CNY `0.234/hour`; it is not a provider invoice.

## Pair Definition And Dependence

For each exact reward group `g`:

```text
pairs_g = successes_g * failures_g
total pairs = sum_g pairs_g
```

A group with three successes and two failures contributes six cross-outcome choices. Root groups are root-conditioned; prefix groups are tied to an exact prefix occurrence and parent lineage. Equal fingerprints from different root occurrences are not pooled.

Pair choices are not independent observations. Multiple pairs can reuse the same success or failure, six actions share a task-seed block, the three seeds share a task, strategies are matched on the same task-seed blocks, and multiple tasks can share a repository. The 174 pairs are therefore a descriptive training-signal proxy, not an effective sample size. The frozen primary analysis resamples 22 task clusters; a repository-cluster sensitivity analysis resamples the 10 repositories to address within-repository dependence.

## Strategy Results

`Pair/USD` and `Pair/1k calls` below use protocol (budget-matched) accounting. Action success rate is successful admitted actions divided by 396. Action calls and USD include only admitted actions; protocol calls and USD additionally charge one prepared task-seed prefix to Fixed and Adaptive.

| Strategy | Reward / Failure | Pairs | Nonzero-pair tasks | Action calls | Action API USD | Budget-matched calls | Budget-matched USD | Pair/USD | Pair/1k calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Root Uniform | 55 / 341 | 71 | 6 | 4,727 | 2.517058 | 4,727 | 2.517058 | 28.21 | 15.02 |
| Fixed Branching | 119 / 277 | 13 | 7 | 3,889 | 2.579893 | 4,681 | 3.025167 | 4.30 | 2.78 |
| Success-oriented Adaptive | 122 / 274 | 26 | 9 | 3,892 | 2.564000 | 4,684 | 3.009274 | 8.64 | 5.55 |
| TRACE Contrastive | 57 / 339 | 27 | 7 | 4,174 | 2.243103 | 4,174 | 2.243103 | 12.04 | 6.47 |
| Cost-aware Contrastive | 73 / 323 | 37 | 7 | 4,190 | 2.368728 | 4,190 | 2.368728 | 15.62 | 8.83 |

Root's 71 pairs came with fewer successes than Fixed or Adaptive because pair yield rewards mixed groups, not success count alone. Fixed's high success count was concentrated in comparatively homogeneous groups and produced only 13 pairs. No single column is a complete strategy objective, and the table is not a superiority ranking.

## Seed Distributions

Each row contains 22 tasks and 132 actions.

| Strategy | Seed | Reward | Pairs | Action Calls | Action USD |
|---|---:|---:|---:|---:|---:|
| Root Uniform | 20261009 | 18 | 18 | 1,578 | 0.833609 |
| Root Uniform | 20261010 | 17 | 19 | 1,576 | 0.836905 |
| Root Uniform | 20261011 | 20 | 34 | 1,573 | 0.846543 |
| Fixed Branching | 20261009 | 42 | 2 | 1,283 | 0.874804 |
| Fixed Branching | 20261010 | 34 | 6 | 1,290 | 0.836854 |
| Fixed Branching | 20261011 | 43 | 5 | 1,316 | 0.868235 |
| Success-oriented Adaptive | 20261009 | 45 | 10 | 1,287 | 0.866606 |
| Success-oriented Adaptive | 20261010 | 37 | 5 | 1,287 | 0.832377 |
| Success-oriented Adaptive | 20261011 | 40 | 11 | 1,318 | 0.865017 |
| TRACE Contrastive | 20261009 | 19 | 7 | 1,396 | 0.721014 |
| TRACE Contrastive | 20261010 | 19 | 13 | 1,386 | 0.793347 |
| TRACE Contrastive | 20261011 | 19 | 7 | 1,392 | 0.728742 |
| Cost-aware Contrastive | 20261009 | 24 | 16 | 1,401 | 0.780913 |
| Cost-aware Contrastive | 20261010 | 23 | 11 | 1,392 | 0.752386 |
| Cost-aware Contrastive | 20261011 | 26 | 10 | 1,397 | 0.835428 |

TRACE's reward total was exactly 19 in every seed, but its pair count varied `7, 13, 7`; equal aggregate reward did not imply stable within-group contrast. Root's pairs varied `18, 19, 34`. Fixed and Adaptive rewards varied more across seeds while their pair totals remained much smaller.

## Task Variance And Stability

Only 12 of 22 tasks produced a nonzero pair under at least one strategy. Per-strategy nonzero-pair task counts were Root 6, Fixed 7, Adaptive 9, TRACE 7, and Cost-aware 7. Ten tasks therefore contributed no pair signal to any arm, and the aggregate pair totals were concentrated in a subset of tasks.

The variance decomposition treats each task's three seeds as repeated values. `Within` is the mean sample variance across seeds within task; `Between` is the sample variance of the 22 task means.

| Strategy | Reward Within | Reward Between | Pair Within | Pair Between |
|---|---:|---:|---:|---:|
| Root Uniform | 0.530 | 3.013 | 3.530 | 4.052 |
| Fixed Branching | 0.864 | 5.277 | 0.136 | 0.134 |
| Success-oriented Adaptive | 0.939 | 4.875 | 0.303 | 0.292 |
| TRACE Contrastive | 0.273 | 3.076 | 0.273 | 0.825 |
| Cost-aware Contrastive | 0.197 | 3.676 | 0.258 | 1.158 |

Between-task reward variance exceeds within-task seed variance for every strategy. Root also has substantial pair variation both across tasks and seeds. The task-level stability artifact gives every task-strategy minimum, maximum, mean, and sample variance and should be used instead of inferring stability from aggregate totals.

## Matched Comparisons

Every comparison uses all 66 matched task-seed blocks. Reported effects are mean per-block differences in the stated `A - B` direction. The frozen protocol's primary 95% interval is a type-7 percentile interval from 50,000 bootstrap replicates that resample the 22 tasks with replacement and retain all three seed deltas inside each sampled task.

Because the 22 tasks come from only 10 repositories, the table also reports a post-hoc repository-cluster bootstrap sensitivity. Exact two-sided cluster sign-flip p-values and within-metric Holm adjustments are post-hoc sensitivities, not frozen protocol tests; they additionally require cluster-effect sign symmetry. Repository sign flips use 10 aggregate repository effects and therefore have coarse resolution.

The execution protocol and task-cluster bootstrap rule were frozen in the repository before evaluation rewards were observed, but the final paired analysis was post-hoc and was not preregistered. The repository-cluster bootstrap, exact sign-flip tests, and Holm adjustments are additional post-hoc sensitivities, not confirmatory tests.

| Contrast (`A - B`) | Metric | Mean Difference | 95% Task-Cluster CI | 95% Repository-Cluster CI | Repository Sign p | Repository Holm p |
|---|---|---:|---:|---:|---:|---:|
| TRACE - Root | Reward | 0.030 | [-0.076, 0.167] | [-0.063, 0.145] | 0.781250 | 1.000000 |
| TRACE - Root | Pairs | -0.667 | [-1.227, -0.182] | [-1.091, -0.200] | 0.062500 | 0.625000 |
| TRACE - Fixed | Reward | -0.939 | [-1.515, -0.439] | [-1.455, -0.464] | 0.015625 | 0.125000 |
| TRACE - Fixed | Pairs | 0.212 | [-0.091, 0.576] | [0.028, 0.493] | 0.093750 | 0.625000 |
| Cost-aware - TRACE | Reward | 0.242 | [-0.015, 0.530] | [0.000, 0.486] | 0.148438 | 0.500000 |
| Cost-aware - TRACE | Pairs | 0.152 | [-0.212, 0.576] | [-0.217, 0.550] | 0.507812 | 1.000000 |

TRACE and Root had similar reward in this design. Root's observed pair advantage over TRACE had both task- and repository-cluster intervals excluding zero, but the post-hoc repository sign result did not survive Holm adjustment. Fixed's observed reward advantage over TRACE also had both intervals excluding zero, while its repository sign p-value became `0.125` after Holm adjustment. The Fixed-TRACE pair intervals disagree at their boundaries, illustrating sensitivity to the clustering unit. Cost-aware's observed improvements over TRACE were uncertain; separately, its observed reward advantage over Root had both bootstrap intervals excluding zero, but its post-hoc repository sign result also failed multiplicity correction (`p=0.125`, Holm `p=0.500`). No post-hoc repository sign result survives multiplicity correction, and no population-wide algorithm ranking follows.

## Shared-Prefix Deduplication

Fixed and Adaptive consumed the same prepared task-seed checkpoint asset. The analysis verifies exactly 66 unique preparation records, each with its own SHA-256, run ID, observed calls, observed USD, and `physical_reuse_count=2`. Protocol accounting charges that prefix independently to both strategies so each arm bears the resources required by its design. Physical accounting adds the asset only once because execution reused it.

This distinction explains why Fixed and Adaptive each have 792 more protocol calls than action calls, while total physical deduplication adds only 792 calls to the entire experiment. TRACE and Cost-aware do not consume those prepared assets; their root trajectories are already included in action usage.

## Infrastructure And Recovery Boundary

The two ProtonMail image failures occurred before model reward and were frozen out without replacement. The b04 symlink incident occurred at patch replay/regrade and invalidated a whole five-strategy suite. Neither class was relabeled as agent failure. Failed, retried, and paid work remains in ledgers and audit evidence.

For admitted units, decisions were persisted before dispatch, completed rollout artifacts could be reused for regrade-only recovery, and usage was reconstructed from observations, retries, failed settlements, and charged prefixes rather than trusting a clamped remaining balance. The report makes no claim about an observed peak concurrency because that telemetry is not part of the formal result evidence.

## Supported Conclusions

- The runtime strictly admitted 120 configurations, 66 matched task-seed blocks, and 1,980 actions over 22 tasks after preserving and excluding infrastructure-contaminated work.
- The five strategies produced materially different descriptive reward, pair, and resource profiles under one common execution and admission path.
- Success-oriented Adaptive and Fixed produced more successful actions than the contrastive arms; Root produced more grouped pairs and higher protocol pair efficiency than every other arm in this run.
- Fixed's observed reward advantage over TRACE is robust to task- and repository-cluster bootstrap intervals in this dataset, but its post-hoc repository sign result does not survive Holm adjustment; this is descriptive evidence, not a significance or superiority claim.
- Task heterogeneity dominates seed variance for reward, and pair signal is sparse: only 12 of 22 tasks produced any pair under any strategy.
- TRACE's stage-two choices used real matched factual suffix rewards, but all evaluation-state probability estimates were the same `4/9` cold start.
- Cost-aware feasibility executed, but homogeneous expected costs prevented formal evidence of cost-based candidate differentiation.

## Unsupported Conclusions

- No strategy is proven generally superior, and the evidence does not support a TRACE or Cost-aware superiority claim.
- There was no PPO, GRPO, or other RL parameter training, policy optimization, or measured downstream model improvement.
- The 1,980 actions and 174 pairs are not independent samples.
- Action success rate is not benchmark task accuracy or deployment success probability.
- Pair count is not gradient quality, effective RL sample size, or proof that training on the pairs would help.
- The estimator is not shown to calibrate or rank r3 tasks/checkpoints; formal evaluation used constant cold start.
- Cost-aware is not shown to exploit heterogeneous candidate costs in r3.
- b04 failures cannot be reported as reward-zero outcomes, and excluded work cannot be merged into admitted totals.
- v0.6 cannot be pooled with r3 as one preplanned experiment.

## Separate v0.6 Evidence

v0.6 is a separate, completed historical formal experiment: a post-hoc budget-semantics revision and continuation of the stopped v0.5 experiment. It contains three held-out tasks, three seeds, five strategies, and 270 actions. Fixed and TRACE each observed one success and one pair, both on Ansible; TRACE used 70 fewer calls and USD `0.183249` less formal model cost than Fixed. Cost-aware was cheapest and produced no reward or pair.

That historical result has only three independent task clusters, both positive outcomes on one task, and no supported significance or superiority conclusion. It is not included in any r3 count, interval, p-value, or chart. See [TRACE v0.6 Revised Continuation: Final Report](formal-comparison-trace-v0.6-results.md).

## Reproducibility And Artifact Map

Regenerate the formal evidence from the local r3 dataset with the stdlib-only analyzer:

```bash
uv run python scripts/analyze_expanded_comparison.py \
  --dataset-root datasets/expanded-comparison-trace-v0.7.1-r3 \
  --output-dir evidence/expanded-comparison-trace-v0.7.1-r3 \
  --bootstrap-repetitions 50000
```

The analyzer revalidates all admitted results, hashes, unit identities, matched blocks, expected totals, and b04 failure identities. It validates estimator evidence through the production loader, cross-checks TRACE factual lineage against referenced root observations, and recomputes reward groups and exact pair arithmetic before writing outputs.

| Artifact | Role |
|---|---|
| `configs/expanded-comparison-trace-v0.7.json` | Frozen reward-blind task selection, strategies, budgets, estimator sources, and analysis rules |
| `configs/expanded-comparison-trace-v0.7.1.json` | Frozen ProtonMail infrastructure exclusion amendment |
| `docs/formal-comparison-admission-trace-v0.7.1.md` | Amendment rationale and intended amended scale |
| `scripts/analyze_expanded_comparison.py` | Reproducible admission audit and statistical analysis |
| `evidence/expanded-comparison-trace-v0.7.1-r3/summary.json` | Authoritative totals, strategy metrics, definitions, and analysis settings |
| `evidence/expanded-comparison-trace-v0.7.1-r3/strategy_summary.csv` | Strategy reward, pair, usage, efficiency, and variance results |
| `evidence/expanded-comparison-trace-v0.7.1-r3/seed_summary.csv` | Per-strategy, per-seed distributions |
| `evidence/expanded-comparison-trace-v0.7.1-r3/paired_comparisons.csv` | All 20 metric contrasts, task- and repository-cluster intervals, and explicitly post-hoc exact sign/Holm sensitivities |
| `evidence/expanded-comparison-trace-v0.7.1-r3/task_strategy_stability.csv` | Task-level means, ranges, and seed variances |
| `evidence/expanded-comparison-trace-v0.7.1-r3/task_strategy_seed.csv` | 330 task-strategy-seed cells and action/protocol accounting |
| `evidence/expanded-comparison-trace-v0.7.1-r3/shared_prefix_assets.csv` | The 66 hash-bound physically reused prefix assets |
| `evidence/expanded-comparison-trace-v0.7.1-r3/audit_snapshot.json` | Ledger, suite, config, result hashes, b04 failure evidence, and matched blocks |
| `evidence/expanded-comparison-trace-v0.7.1-r3/charts/*.svg` | Deterministically generated report figures |

Raw r3 controller results and ledgers remain under `datasets/expanded-comparison-trace-v0.7.1-r3/` locally. They are the analyzer inputs, while the compact `evidence/expanded-comparison-trace-v0.7.1-r3/` directory is the generated formal result evidence suitable for review.
