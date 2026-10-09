# Sampling 004 Budget Sensitivity Study

## Scope

Sampling 004 studies suffix-call budget sensitivity without modifying Sampling 002 or 003. It has two evidence streams:

1. Exact stop-time Patch reconstruction from the six existing Sampling 003 trajectories at suffix calls 15, 20, 25, and 30.
2. Six new, independently restored continuations with a 20-call suffix budget.

The 20-call continuations produced mixed rewards, so the predeclared gate stopped the study before any 25-call paid continuation. Six and only six new model continuations were run.

## Protocol

The paid configuration is `configs/sampling-004-budget-20.json` with experiment ID `prefix-values-sampling-004-budget-20`.

- Model route: `deepseek/deepseek-flash`; response metadata reports `deepseek-flash`
- Agent: mini-swe-agent `2.4.6` through the existing checkpoint adapter
- Sampling: temperature `0.7`, maximum output 8,192 tokens per request
- Suffix calls: at most 20 after independent checkpoint restore
- Suffix cost: `$0.025` pre-request soft limit per branch
- Wall time: 1,800 seconds per branch
- Continuations: one per existing checkpoint, six total
- Retries: one attempt; no automatic paid rollout retry
- Collection stop lines: `$0.24` observed model cost and 14,400 observed wall seconds
- Verifier: task verifier followed by pristine Patch replay in a fresh Alibaba sandbox

The API and recorded trajectories expose the stable route/model identifiers above but not an immutable backend weight revision. Sampling 004 otherwise matches Sampling 003's model, Agent, temperature, output cap, checkpoints, sandbox adapter, and pristine-regrade policy. Its call and cost limits intentionally differ.

Dry-run validation found six unique checkpoint fingerprints and no missing state. Configured maximum suffix cost was `$0.15`, below the external `$0.24` stop line. The reused, deduplicated shared-prefix cost is `$0.011401278` and is reported separately from new spend.

## Paid 20-Call Results

| Task | Step | Reward | Outcome | Calls | Input | Cached | Output | First edit | Suffix cost | Patch bytes |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Element | 3 | 0.0 | Budget-truncated failure | 20 | 326,569 | 309,120 | 5,992 | None | `$0.014279820` | 0 |
| Element | 7 | 1.0 | Budget-truncated success | 20 | 476,107 | 457,472 | 12,663 | 16 | `$0.023530932` | 4,362 |
| Element | 12 | 1.0 | Budget-truncated success | 20 | 727,535 | 707,840 | 10,598 | 14 | `$0.022873140` | 5,110 |
| Flipt | 3 | 0.0 | Budget-truncated failure | 20 | 421,823 | 398,336 | 8,229 | None | `$0.019310916` | 0 |
| Flipt | 7 | 0.0 | Budget-truncated failure | 20 | 482,047 | 457,472 | 4,107 | None | `$0.015045732` | 0 |
| Flipt | 12 | 0.0 | Budget-truncated failure | 20 | 559,384 | 542,848 | 9,094 | None | `$0.019130688` | 0 |
| **Total** | | **2/6** | | **120** | **2,993,465** | **2,873,088** | **50,683** | | **`$0.114171228`** | **9,472** |

All six ended with `LimitsExceeded` at exactly 20 suffix calls. The two successful branches had non-empty Patch hashes and passed pristine regrade. The other four worktrees remained unchanged and their empty patches received reward zero. No branch crossed the `$0.025` soft cost limit; the highest branch cost was `$0.023530932`, below the requested `$0.03` hard ceiling. There were no infrastructure failures or retries.

Stable Harbor rollout jobs are:

- `prefix-values-sampling-004-budget-20-d99b487200-step-0003-branch-000`
- `prefix-values-sampling-004-budget-20-d99b487200-step-0007-branch-000`
- `prefix-values-sampling-004-budget-20-d99b487200-step-0012-branch-000`
- `prefix-values-sampling-004-budget-20-40e5b41942-step-0003-branch-000`
- `prefix-values-sampling-004-budget-20-40e5b41942-step-0007-branch-000`
- `prefix-values-sampling-004-budget-20-40e5b41942-step-0012-branch-000`

Each job contains the complete trajectory, per-call checkpoints, final Patch, phase result, and a corresponding `-regrade` job.

## Sampling 003 Stop-Time Reconstruction

Each Sampling 003 suffix checkpoint contains a hash-validated manifest, agent state, HEAD-to-index Patch, index-to-worktree Patch, exact untracked-file archive, and Git status. This is sufficient to reconstruct code state without executing future trajectory steps. `adaptive_rollout.snapshot.export_checkpoint_patch` validates checkpoint hashes, rejects ambiguous staged/unstaged overlap, safely restores the declared untracked archive into an isolated Git repository, and exports one binary Patch.

Of 24 requested stop points, 22 are observable. Flipt Steps 7 and 12 terminated on cost after suffix call 29, so no actual call-30 checkpoint exists. Those two requested states are marked unobservable rather than inferred from the final Patch.

Seven observable states had an empty Patch and reuse the already established same-task/base pristine empty-Patch reward zero. Four call-30 states had stable patch-id equality with their Sampling 003 final Patch and reuse its pristine reward one. The remaining 11 points reduced to seven unique Patches; each was independently replayed in a fresh Alibaba sandbox and all seven received reward one. Patch-id deduplication only avoids repeating identical verifier work and does not merge distinct states.

| Task | Step | Call 15 | Call 20 | Call 25 | Call 30 |
|---|---:|---:|---:|---:|---:|
| Element | 3 | 0 | 1 | 1 | 1 |
| Element | 7 | 1 | 1 | 1 | 1 |
| Element | 12 | 0 | 0 | 1 | 1 |
| Flipt | 3 | 0 | 0 | 1 | 1 |
| Flipt | 7 | 0 | 0 | 1 | Unobservable |
| Flipt | 12 | 1 | 1 | 1 | Unobservable |

These are stop-time Patch rewards: if the realized Sampling 003 trajectory had stopped and submitted at that point, the reconstructed Patch would have received the shown reward. First modification is not used as a reward proxy. A successful intermediate Patch is not itself a success probability and is not presented as a fresh continuation from that intermediate state.

The independent Sampling 004 result and Sampling 003 stop-time result differ at 20 calls for Element Step 3, Element Step 12, and Flipt Step 12. Descriptively, the two realized stop outcomes per cell are:

| Task | Step | Sampling 003 prefix | Independent Sampling 004 | Combined realized outcomes |
|---|---:|---:|---:|---:|
| Element | 3 | 1 | 0 | 1/2 |
| Element | 7 | 1 | 1 | 2/2 |
| Element | 12 | 0 | 1 | 1/2 |
| Flipt | 3 | 0 | 0 | 0/2 |
| Flipt | 7 | 0 | 0 | 0/2 |
| Flipt | 12 | 1 | 0 | 1/2 |

This demonstrates stochastic outcome variation at a nominal 20-call stop, but `n=2` and the ex-post nature of one observation make the ratios unsuitable as calibrated probabilities.

## Budget-Conditioned Values

`adaptive_rollout.budget_values` builds rows with schema `are-budget-value-v0.1` for:

`V(s, b) = P(pristine_regrade_reward == 1 | checkpoint state s, remaining budget b)`

The key includes task, checkpoint fingerprint, suffix-call limit, suffix cost/time limits, model, and sampling configuration. Each row records observation and success counts, the empirical sample rate, outcomes, termination reasons, and mean actual calls, input/cached/output tokens, model cost, and rollout wall time. The generated table is `datasets/prefix-values-sampling-004/budget-values.jsonl`.

Formal one-sample reward relationships are:

| Task | Step | 15 calls | 20 calls | 30 calls |
|---|---:|---:|---:|---:|
| Element | 3 | 0 | 0 | 1 |
| Element | 7 | 0 | 1 | 1 |
| Element | 12 | 0 | 1 | 1 |
| Flipt | 3 | 0 | 0 | 1 |
| Flipt | 7 | 0 | 0 | 1 |
| Flipt | 12 | 0 | 0 | 1 |

The 15-call Sampling 002 policy did not explicitly declare Sampling 003/004's `max_tokens=8192`, and every cell has only one formal observation per budget. The table therefore preserves policy configuration instead of silently pooling it. The results suggest different realized sensitivity thresholds, but do not support a reliable checkpoint ranking or monotonic probability curve. Sampling 004 has a non-degenerate reward distribution at 20 calls, while the per-checkpoint estimates remain severely under-sampled.

## Cost And Time

- New paid continuation model cost: `$0.114171228`
- Reused deduplicated prefix model cost: `$0.011401278`
- Budget-matched prefix plus new suffix cost: `$0.125572506`
- New rollout wall time: 1,441.52 seconds
- New formal pristine-regrade wall time: 972.41 seconds
- Seven unique intermediate pristine regrades: 1,163.71 seconds
- Total measured sandbox wall time: 3,577.64 seconds
- Verification-only sandbox wall time: 2,136.12 seconds

At the published `CNY 0.234/hour` reference rate, total sandbox time is approximately `CNY 0.233`, of which verification is approximately `CNY 0.139`. Regrade-only work made no model calls. Actual Alibaba billing, storage, registry, and network charges remain unavailable.

## Controller Interface

`adaptive_rollout.controller` defines the minimum data contract without implementing a policy:

- `RemainingBudget`: calls, cost, wall time, optional remaining input/output tokens, and optional per-call output-token cap
- `BudgetValueEstimate`: estimated success probability, sample count, budget, and expected incremental cost
- `ControllerContext`: checkpoint fingerprint/features, remaining budget, candidate value estimates, and allowed actions
- `BudgetAwareController`: a protocol returning `continue`, `branch`, or `stop`

This is intentionally an interface only. Current sample counts are insufficient to train or validate a Controller.

A fair future comparison must predeclare one aggregate resource envelope and apply it to all methods:

- Root Sampling starts independent root rollouts and charges every model call.
- Fixed Branching uses fixed checkpoints, branch counts, and per-branch budgets selected without outcomes.
- Adaptive Allocation may choose continue, branch, or stop, but receives the same total call and model-cost envelope.
- Shared prefix cost is charged once when physically reused, while suffix calls, retries, and verifier/sandbox cost remain separately reported.
- Tasks, sampling seeds or randomized trial assignments, model route, verifier, and success metric must be matched.

Comparing 30 calls against 15 calls is a budget comparison, not evidence for adaptive allocation.

## Next Stage

Do not begin Controller experiments yet. The immediate scientific limitation is task coverage followed by replication:

1. Add at least four heterogeneous SWE-bench Pro tasks selected without outcome knowledge, preparing the same checkpoint depths but not automatically expanding in this study.
2. Use a predeclared crossed budget design across tasks and checkpoints. Replicate each checkpoint-budget cell at least three times for a pilot and five times before fitting a probability model.
3. Preserve the current 20-call mixed data as pilot evidence; do not backfill only cells whose outcome is inconvenient.

Task diversity has the highest next marginal value because two repositories cannot evaluate cross-task generalization. Replication must accompany the new tasks, but large Controller development should wait until the crossed table contains both outcomes across several tasks.

## Artifacts And Completion

- Configuration: `configs/sampling-004-budget-20.json`
- Study data: `datasets/prefix-values-sampling-004/`
- Paid dataset: `datasets/prefix-values-sampling-004/budget-20/`
- Stop-time metadata: `datasets/prefix-values-sampling-004/intermediate-regrades.jsonl`
- Budget-conditioned table: `datasets/prefix-values-sampling-004/budget-values.jsonl`
- Intermediate Harbor regrades: `~/Projects/SWE-bench_Pro-os/jobs/prefix-values-sampling-004-intermediate-*-regrade/`

No 25-call paid continuations, Estimator training, Controller implementation, Modal setup, or large Expansion was performed. Alibaba reported zero active sandboxes after the study; reusable templates and mirrored images were retained.

The subsequent executable Controller v1, real BRANCH/CONTINUE/STOP acceptance, estimator implementation, and heterogeneous task preparation are documented in `docs/budget-controller-v1.md`. Sampling 004 records remain unchanged.
