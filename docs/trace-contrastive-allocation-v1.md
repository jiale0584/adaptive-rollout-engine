# TRACE-Style Contrastive Rollout Allocation

## Scope

This implementation adds two independent Controller strategies without replacing the existing success-oriented `adaptive` strategy:

- `trace_contrastive`: a reference reward-contrast allocator based on TRACE.
- `cost_aware_contrastive`: a Coding-Agent extension that optimizes the same contrast objective under expected multidimensional action costs.

The implementation allocates and evaluates rollouts. It does not train a policy model and makes no claim of RL performance improvement. The relevant sources are TRACE v2, Sections 3-4, Algorithm 1, Appendices E.5-E.6 ([arXiv:2606.11119](https://arxiv.org/abs/2606.11119v2)), and Tree-GRPO's agent-step tree construction ([arXiv:2509.21240](https://arxiv.org/abs/2509.21240v3)).

## Direct TRACE Components

For root success estimate `p` and `m` fresh root rollouts, TRACE Eq. (12) is implemented exactly:

```text
U_root(p, m) = 1 - p^m - (1 - p)^m,  m >= 2
U_root(p, 0) = U_root(p, 1) = 0
```

This is the predicted probability that a root group contains at least one success and one failure. A fresh root group is never activated with exactly one rollout, matching the paper's feasible set `{0} union {2, ..., M}`.

For a prefix with observed factual reward `r`, success estimate `p`, and `k` new continuations, TRACE Eq. (15) is implemented exactly:

```text
q_same = r * p + (1 - r) * (1 - p)
U_prefix(p, r, k) = 1 - q_same^k
```

This is the predicted probability that at least one continuation flips the factual reward. All-zero, all-one, already-mixed, `k=0`, and probability boundary cases have explicit tests.

The root and prefix integer allocation problems follow TRACE Eqs. (13) and (16). `allocate_trace_two_stage` implements Algorithm 1's allocation order: solve the exact global root budget, then allocate exactly `m_i N` continuations among factual-reward prefix occurrences for each active root. If an active root has no eligible prefix, that local budget is explicitly returned as fallback root rollouts, matching Appendix E.5. Small action spaces are solved by exact enumeration, equivalent in objective to the paper's dynamic-programming prescription. Search spaces above the configured bound use a deterministic diminishing-marginal-utility fallback and record that solver in every decision. In-flight actions are treated as committed but unobserved samples: their budget is reserved, their reward is never guessed, and later decisions only see a reward after completion.

TRACE's tree-backed target principle, Eq. (18), motivates an optional online Beta update of the allocation probability using completed descendant rewards. This implementation does not train TRACE's Qwen critic; it combines the frozen estimator prior with observed binary outcomes. Turning that update off yields a cleaner fixed-predictor reference ablation.

## Coding-Agent Adaptations

These items are extensions, not claims from TRACE:

- Existing SWE-bench checkpoints can lack a free factual terminal suffix. Until the first real result exists, such a prefix is bootstrapped as a fresh local group; after completion, subsequent siblings use the exact outcome-flip utility. A pre-existing factual reward may be configured only with explicit provenance.
- `BRANCH` creates independent siblings from the same checkpoint. `CONTINUE` creates one child from the produced segment checkpoint and is capped at one allocation for that parent; repeated same-anchor sampling uses `BRANCH`. Rewards are grouped by the exact parent node/fingerprint; different checkpoints are never pooled as local contrast. A generated checkpoint's pristine verifier result is explicitly labeled `verified_endpoint_reward`: using it as the next segment's flip reference is an endpoint-improvement extension, not TRACE's matched terminal factual suffix.
- Completed actions create persisted execution-tree nodes and edges with parent/child IDs, source and child fingerprints, action index, endpoint reward, and contrast-group ID. Resumable checkpoints store an observed endpoint reward rather than masquerading as terminal TRACE leaves. Completion order cannot change lineage.
- The runtime retains every node/edge for audit while the legacy execution frontier exposes one latest `CONTINUE` target per configured candidate. Independent siblings remain available through repeated `BRANCH` actions.
- The allocator can update its probability with only completed in-run rewards. In-flight and future rewards are absent from `ControllerContext`.

## Cost-Aware Extension

The cost-aware strategy uses the same mixed/flip objective and exact enumeration, but rejects allocations whose expected incremental resources exceed the currently available budget. Each option records:

- model calls;
- expected input/output tokens;
- expected model API cost;
- checkpoint creation and restore time;
- sandbox execution time;
- verifier/pristine-regrade time;
- shared prefix cost as a separately reported sunk cost.

Shared prefix creation is charged once in complete-experiment accounting and is not added again to marginal branch costs. Actual calls, tokens, model cost, rollout wall, regrade wall, and retry wall continue to be settled by the existing scheduler after completion. Expected costs guide selection; reservations remain the hard concurrency feasibility mechanism. Provider request limits remain soft and may overshoot by one request, as already documented by the runtime.

Exact enumeration is used for the intended small action budgets. It maximizes total expected contrast subject to action, calls, model-dollar, token, and wall constraints, with deterministic lower-cost tie-breaking. Larger search spaces use an auditable marginal-utility-per-model-dollar approximation while the runtime still enforces all reservation dimensions.

## Controller Differences

| Strategy | Objective | Uses completed reward | Uses value estimate | Uses incremental cost | Stops after success |
|---|---|---:|---:|---:|---:|
| Root Uniform | Predeclared uniform root count | No allocation update | No | Budget only | No |
| Fixed Branching | Predeclared checkpoint plan | No allocation update | No | Budget only | No |
| Success-oriented Adaptive | Predicted success plus exploration/readiness | Yes | Yes | Model-cost penalty | Configurable |
| TRACE-style Contrastive | Probability of mixed/flip reward groups | Yes, group-local | Yes | Feasibility only | No |
| Cost-aware Contrastive | Contrast under expected resource constraints | Yes, group-local | Yes | Calls/tokens/model/checkpoint/sandbox/regrade | No |

All five strategies use the same `ROOT`, `BRANCH`, `CONTINUE`, and `STOP` decisions, Harbor workers, pristine regrade, retry policy, reservation ledger, and actual-usage settlement. The online checkpoint strategy is a Coding-Agent adaptation over prepared trajectories. The pure two-stage planner is the faithful Algorithm 1 allocation reference; the runtime does not yet automate generation of root rollouts and immediate extraction of their internal prefix occurrences in one command.

## RL-Oriented Metrics

`are-controller-run-v0.3` retains the old success and accounting fields and adds `trajectory_tree` plus `rl_oriented_metrics`.

- **Mixed-reward group rate:** a custom diagnostic, mixed groups divided by observed groups with at least two real binary outcomes.
- **TRACE effective descendant ratio:** descendants belonging to mixed groups divided by all sampled descendants, corresponding to the weighting principle in TRACE Eq. (20).
- **TRACE effective root group ratio:** mixed root groups divided by declared root groups, corresponding to TRACE Eq. (21).
- **Informative root groups:** root-conditioned groups containing both outcomes.
- **Informative prefix groups:** exact-parent prefix groups containing both outcomes.
- **Success-failure pair count:** for each group, `successes * failures`, summed across groups.
- **Pairs per incremental model USD:** pair count divided by action-only model cost.
- **Pairs per total model USD:** pair count divided by prefix-inclusive model cost.
- **Pairs per sandbox CNY:** pair count divided by the existing reference-rate sandbox estimate.
- **Controller best-of-budget task success rate:** tasks with at least one verified success divided by tasks in the run. This is retained under the compatibility key `task_success_rate`; it is not final-policy accuracy.
- **Rollout wall-clock time:** end-to-end Controller wall time.

USD and CNY are not combined into a fabricated scalar exchange rate. The result reports both components and marks the cross-currency combined value unavailable. These metrics measure potential binary training contrast only; they are not measurements of gradient quality, policy learning, or downstream model improvement.

## Validation

Offline tests cover:

- TRACE root and prefix equations and probability boundaries;
- zero, one, and mixed observed rewards;
- the prohibition on one fresh root rollout;
- exact allocation and multidimensional cost feasibility;
- completed-reward-only posterior updates;
- different Success-oriented, TRACE-style, and cost-aware decisions;
- strict checkpoint-local reward grouping;
- scheduler reservation and actual settlement regressions;
- mocked dispatch from `trace_contrastive` through the real Harbor continuation entry point;
- persisted node/edge lineage and v0.3 metrics.

No paid rollout was required in this round. No evaluation task reward was read, generated, or used for tuning.

## Current Data Limits

The frozen development evidence has four task groups and 12 checkpoint cells, but only one independent outcome per checkpoint-budget cell. There are 5 successes and 7 failures globally, yet there are no repeated same-checkpoint outcomes from which to estimate an empirical local mixed-group rate. Rewards at different Step 3/7/12 checkpoints are not treated as siblings.

Consequently:

- the global cold-start probability is weak and task-confounded;
- value calibration and within-task ranking remain exploratory;
- cost-aware choices are mostly driven by configured/reserved costs until repeated outcomes exist;
- the implementation can be validated, but no algorithm comparison or RL gain can be inferred.

At least three independent outcomes per checkpoint-budget cell and at least five development task groups remain the minimum useful next evidence target. Five outcomes per cell is preferred.

## Frozen Comparison V0.4

`configs/algorithm-comparison-suite-trace-v0.4.json` preserves the earlier three-strategy protocol as a separate file and freezes a new five-strategy design:

1. Root Uniform Sampling.
2. Fixed Branching.
3. Success-oriented Adaptive.
4. TRACE-style Contrastive Allocation.
5. Cost-aware Contrastive Allocation.

Each strategy-seed run contains all three untouched evaluation tasks. Three seeds produce 15 formal strategy-seed units. Every unit receives 216 calls, `$0.54`, 32,400 wall seconds, and the same token envelopes. Checkpoint strategies pay a 36-call shared-prefix reservation plus eighteen 10-call actions; Root pays eighteen 12-call actions. Physically reused prefixes are charged once to every strategy replicate that consumes them. At nine checkpoint groups and eighteen actions, the formal contrastive arm uses the recorded marginal fallback rather than exact enumeration; exact Algorithm 1 allocation remains covered by the reference planner and small-budget tests.

The frozen ablations isolate contrastive objective, prefix branching, value estimation, cost awareness, continuation frontier, and online tree-backed updates. Development data alone must be used for all ablations. Evaluation rewards stay sealed until code, evidence hashes, candidates, seeds, and materialized configs are frozen. Formal runs reject injected factual labels. Formal root probabilities are derived by the runtime from hash-pinned, development-task-allowlisted evidence rather than trusted from a free-form config value.

The API records requested temperature and replicate seed, but DeepSeek's provider interface does not guarantee deterministic sampling from that seed. Comparisons therefore require all three predeclared replicates and must report this limitation.

## Recommended Next Execution

The minimum infrastructure acceptance is two development continuations under the two new strategies, at most `$0.025` each and `$0.05` total model reservation. This should verify real lineage, contrast grouping, and cost settlement without touching evaluation tasks.

After that acceptance, the full frozen comparison reserves at most `$8.10` model cost across 15 strategy-seed units, before any provider soft-limit overshoot. Prefix trajectories may be physically shared within a seed but must be charged according to the protocol. Three evaluation tasks are still too few for a strong generalization claim, so final intervals must be labeled exploratory.
