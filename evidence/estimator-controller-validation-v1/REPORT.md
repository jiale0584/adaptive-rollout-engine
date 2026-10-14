# Estimator And Controller Offline Validation

## Scope

This is a local, read-only replay. It made no paid model calls, created no Sandbox, ran no new SWE-bench Pro task, and did not modify historical data. Features are restricted to the original checkpoint-visible `are-prefix-features-v0.1` values.

## Out-of-sample prediction

Primary evidence is the existing 10-fold leave-one-repository-out (LORO) evaluation. It is stricter than task grouping: every task, seed, checkpoint, and continuation from the held-out repository is excluded from fitting. It covers 198 checkpoints and 396 continuations from 22 tasks and 10 repositories.

Each LORO fold tests 1 repository containing 1-3 tasks, 9-27 checkpoints, and 18-54 continuations; training therefore contains 19-21 tasks, 171-189 checkpoints, and 342-378 continuations. No checkpoint or continuation from a held-out task enters its fold's fit.

| Validation | Model | AUROC | Brier | Log loss |
|---|---|---:|---:|---:|
| LORO | Constant | 0.248809 | 0.219855 | 0.634697 |
| LORO | Logistic | 0.771790 | 0.163733 | 0.539338 |
| LOTO sensitivity | Constant | 0.037754 | 0.223844 | 0.644275 |
| LOTO sensitivity | Logistic | 0.753466 | 0.171314 | 0.558692 |

LOTO uses 22 folds. Every fold trains on 21 tasks, 189 checkpoints, and 378 continuations, then tests on one disjoint task with 9 checkpoints and 18 continuations. Repository overlap is allowed in LOTO, so LORO remains primary.

The LORO Logistic improves pooled Brier by -0.056122 and log loss by -0.095359. Existing repository-cluster uncertainty remains material: the log-loss difference interval crosses zero, while the Brier interval does not. This is exploratory predictive association, not stable calibration proof.

## Overconfidence

LORO predictions range from 2.521e-164 to 0.999944. There are 12 checkpoints below 0.01 and 7 above 0.99. The maximum prediction belongs to a checkpoint with two failures, demonstrating real tail overconfidence.

Teleport Step 27/33 are outside training support: training positions are 3/7/12 with 10 remaining calls, while the replay states are positions 27/33 with 1,000 remaining calls. Their repository-held-out predictions are 0.966432 and 0.999801. Their high values can therefore be explained by extrapolation and must not be treated as calibrated probabilities.

## Controller impact

The real `AdaptiveAllocationController` was replayed on 66 task-seed blocks with identical Step 3/7/12 candidates and the same 10-call, USD 0.025, 1,500-second action budget. Constant cold start uses the frozen 4/9 estimate. Logistic uses the repository-held-out model and then exact empirical evidence only after the selected historical observation completes.

The initial action changes in **25 of 66 blocks (37.9%)**. Constant selects {'12': 66}; Logistic selects {'3': 22, '7': 3, '12': 41}.

| Task / seed | Constant action / probability / score | Logistic action / probability / score |
|---|---:|---:|
| `instance_gravitational__teleport-af5e2517de7d18406b614e413aca61c319312171-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` / 20261009 | Step 12 / 0.444444 / 0.795504 | Step 7 / 0.443272 / 0.809981 |
| `instance_gravitational__teleport-af5e2517de7d18406b614e413aca61c319312171-vee9b09fb20c43af7e520f57e9239bbcf46b7113d` / 20261011 | Step 12 / 0.444444 / 0.795504 | Step 3 / 0.170744 / 0.535453 |
| `instance_ansible__ansible-9a21e247786ebd294dafafca1105fcd770ff46c6-v67cdaa49f89b34e42b69d5b7830b3c3ad3d8803f` / 20261011 | Step 12 / 0.444444 / 0.795504 | Step 3 / 0.178148 / 0.542857 |

Each two-action trace records candidate scores, visible-observation count, selected action, completion timestamp, reward, actual calls, and actual cost. Decision 0 sees zero outcomes. Its selected outcome is appended only after the decision and before decision 1. Generated child `CONTINUE` actions are excluded because complete counterfactual outcomes do not exist.

After that completion-gated update, the two policies' second actions differ in 41 of 66 blocks. The second selected action uses run-local exact evidence in 0 Constant traces and 26 Logistic traces; otherwise the completed checkpoint remains visible among candidate scores even when another checkpoint wins.

Every displayed action is `BRANCH`. The common Controller reason is that posterior value plus uncertainty/cold-start exploration, feature readiness, and the expected-cost penalty produced the highest legal score. The detailed trace preserves each component, estimate source, and the common 10-call / USD 0.025 / 1,500-second budget.

This proves that predictions affect actual Controller choices. It does not prove better success: after policies diverge, the historical table contains sparse sampled outcomes rather than all policy-induced counterfactual trajectories.

## Small real comparison plan

- Strategies: existing Adaptive Controller, Fixed Branching, and Root Uniform.
- Design: 3 reward-blind tasks from distinct repositories, 3 shared seeds, 6 actions per task-strategy-seed.
- Total endpoints: 162 Actions across 27 matched strategy-seed units, plus 9 shared checkpoint-preparation trajectories.
- Action limits: Root 12 calls; Fixed/Adaptive suffix 10 calls; source preparation 12 calls per task-seed.
- Paid-call ceiling: 1,836 physical calls when Fixed and Adaptive share preparation; 1,944 protocol-accounted calls when each strategy is charged its own prefix allowance.
- Model-cost envelope: USD 4.86 under the existing USD 0.54 per three-task strategy-seed unit cap.
- Canary: one complete task-seed block, 18 endpoint Actions, at most 204 physical calls, before authorizing the remaining blocks.
- Reward: identical pristine replay and Verified Reward; infrastructure failures remain null rather than zero.
- Stop: six actions or hard call/USD/token/wall budget per task-strategy-seed; stop the suite on admission/hash/accounting failure. Keep Adaptive `stop_on_success=false` for equal opportunity counts.

The legacy runtime supports all three strategies, but the current formal materializer requires five strategies. A new three-strategy protocol/materialization path must be frozen and locally validated before paid authorization. That is the remaining engineering blocker.

## Conclusions

1. The Estimator has measurable sample-out predictive association: Logistic beats Constant on pooled LORO AUROC, Brier, and log loss. Evidence is exploratory, heterogeneous, and not sufficiently calibrated for literal probability interpretation.
2. The predictions materially change Controller decisions in 25/66 matched blocks under identical budgets.
3. Runtime execution, accounting, verification, and offline policy behavior are ready for a final small comparison. The experiment is not ready to launch until a three-strategy frozen materialization is added and its no-paid-call canary validation passes.
