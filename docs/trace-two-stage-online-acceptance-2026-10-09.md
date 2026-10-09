# TRACE Two-Stage Online Acceptance

Date: 2026-10-09

## Implementation

The controller now supports an explicit `trace_two_stage` execution mode for both
`trace_contrastive` and `cost_aware_contrastive`:

1. Allocate fresh Root groups with the existing TRACE Root utility.
2. Execute the committed Root plan through Harbor and wait at a stage barrier.
3. Extract hash-valid internal agent-step checkpoints. Final and invalid states are rejected.
4. Persist each occurrence with its source Root action, depth, fingerprint, consumed cost,
   and the Root trajectory's terminal factual reward.
5. Allocate exactly `m_i * N` continuations within each Root. Occurrences with equal state
   fingerprints remain separate groups.
6. Restore every allocated branch independently through Alibaba Agent Sandbox.
7. Use same-Root pristine rollouts as the existing fallback when no legal prefix exists.
8. Settle actual calls, tokens, model cost, and wall time against the global budget. Root
   trajectory creation is charged once; restored branches charge suffix increments only.

The stage plan is written atomically to `trace_two_stage_state.json`. Completed child stages
are reused on restart, so a coordinator restart does not duplicate paid Root work.

## Method Boundary

- Original TRACE: Root mixed-outcome utility, matched terminal factual-suffix flip utility,
  the Root barrier, and Root-local `m_i * N` allocation are unchanged.
- Online extension: budget-conditioned success estimates use only completed, visible evidence.
- Cost-aware extension: the same utility is optimized under expected calls, tokens, model
  dollars, restore, sandbox, and verifier resources. It does not alter the TRACE utility.
- Coding-agent extension: checkpoints are legal agent-step states restored in a fresh Harbor
  sandbox. Segment `CONTINUE` remains a separate deeper-state operation and is not used as a
  replacement for repeated TRACE branches.
- Reward labels: `root_terminal_factual_suffix` is stored as
  `matched_terminal_factual_reward`; generated/regraded endpoints are stored as
  `verified_endpoint_reward`. They are not pooled under one provenance label.

## Test Acceptance

`uv run python -m unittest discover -s tests -v` passed 64 tests. The mocked integration test
executes two Roots, extracts two internal checkpoints only after the barrier, performs the
Root-local allocation, restores two branches, verifies lineage, and confirms that shared
prefix model cost is not charged twice. Existing planner tests cover no-prefix Root fallback.

## Alibaba Branch Acceptance

The successful canaries used the existing OpenLibrary Step 3 checkpoint and pristine replay
verifier. Both historical reference labels were explicitly supplied as
`verified_endpoint_reward=0.0`; they were not represented as matched terminal factual suffixes.

| Strategy | Calls | New model cost | Reward | Failures | Cleanup |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRACE-style Contrastive | 2 | $0.000477438 | 0.0 | 0 | 0 residual sandboxes |
| Cost-aware Contrastive | 2 | $0.000368238 | 0.0 | 0 | 0 residual sandboxes |

Total new successful-continuation model cost was `$0.000845676`, below the `$0.05` aggregate
limit and the per-action limits. A preceding Element attempt failed before model use because
its current ACR tag was unavailable. It settled zero calls and zero incremental model cost,
was not converted to reward zero, and is retained at
`datasets/trace-continuation-acceptance-20261009` as infrastructure-failure evidence.

Successful local results:

- `datasets/trace-continuation-acceptance-20261009-retry-001/controller_run.json`
- `datasets/cost-aware-continuation-acceptance-20261009/controller_run.json`

These are branch-level cloud acceptances, not a complete cloud execution of the two-stage
algorithm. A real two-stage run requires at least two paid Root samples before any continuation;
that was intentionally not attempted under this canary budget. The complete Root-to-Prefix
flow is therefore simulation-integrated, while real restore, scheduling, lineage, reward-group,
budget settlement, verifier, and cleanup behavior are cloud-accepted for both new policies.

## Comparison Protocol

`configs/algorithm-comparison-suite-trace-v0.4.json` is preserved. Version `v0.5` switches the
two contrastive strategies to online Root-to-Prefix execution and freezes:

- identical held-out tasks, model, verifier, global budget, concurrency, retries, and metrics;
- six Root actions plus twelve local/fallback actions for each two-stage strategy;
- one-time Root-prefix charging and incremental continuation charging;
- online-only result visibility and occurrence-scoped reward grouping;
- a numeric cost-aware wall-time decomposition;
- separate matched factual-suffix and verified endpoint statistics.

The five-strategy comparison is not ready to launch. Runtime support is ready, but the 15
strategy-seed configs are not materialized and the held-out checkpoints required by Fixed and
Success-oriented Adaptive remain unprepared. The held-out tasks were not used for this canary
or estimator tuning. No `$8.10` comparison run was started.

## Remaining Limits

- Three held-out tasks and three provider-level replicates support only exploratory intervals.
- Provider sampling has no guaranteed deterministic seed.
- Sandbox CNY is a reference-rate estimate, not a provider invoice or hard billing cap.
- Infrastructure-failed Root actions abort the committed Root stage rather than becoming labels.
- Dynamic two-stage restart reuses completed stages, but interruption inside an active child
  action follows the existing conservative action journal and retry rules.
