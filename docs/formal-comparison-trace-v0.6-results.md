# TRACE v0.6 Revised Continuation: Final Report

Status: `completed_revised_continuation`

## Interpretation Boundary

TRACE v0.6 is a post-hoc budget-semantics revision and continuation of the stopped, frozen v0.5 experiment. It is not the original v0.5 experiment. The v0.5 protocol, Suite Hash, raw results, failed status, ledger, analysis, and historical report remain unchanged. Version v0.6 kept every strategy algorithm, Estimator, task, Seed, model and sampling parameter, Action Budget, Unit hard budget, and verifier unchanged.

The revision treats Action USD as a soft stop target because the provider can finish one request beyond it. Every tail is recorded and charged. Unit and Global Calls, USD, wall, input-token, and output-token limits remain hard; non-USD Action overruns remain invalid.

## Completion And Provenance

- v0.5 source Suite SHA-256: `d70cca721ed3562c999e3555cefd9dd3167f1274f608103cf01117379e83d393`
- v0.6 revised Suite SHA-256: `7309f6fe23da6c11d133bf6f677198cb5df12088d4ffe7361913a4c5956c26e0`
- Completed configurations: 15/15
- Hash-pinned v0.5 carry-over configurations: 5
- Newly completed v0.6 configurations: 10
- Remaining configurations: 0

The five carry-over results were validated against their original manifest, config, unit-spec, result hashes, and execution-semantics projection. The v0.6 ledger references the original files and does not rewrite their Suite or unit identities.

## Strategy Results

| Strategy | Seeds | Reward | Success-Failure Pairs | Calls | Model USD |
|---|---:|---:|---:|---:|---:|
| Root Uniform | 3 | 0 | 0 | 646 | 0.415085 |
| Fixed Branching | 3 | 1 | 1 | 646 | 0.618873 |
| Success-oriented Adaptive | 3 | 0 | 0 | 640 | 0.654115 |
| TRACE Contrastive | 3 | 1 | 1 | 576 | 0.435624 |
| Cost-aware Contrastive | 3 | 0 | 0 | 573 | 0.373930 |

Fixed Branching's positive result is the carried `fixed_branching-seed-20261010` Ansible Step 12 result that v0.5 rejected only for its USD 0.000302486 Action tail. TRACE Contrastive's positive result is `trace_contrastive-seed-20261009`, Ansible, at the prefix rooted at Root Action 000 Step 3. Both produced one success-failure pair. No other task or strategy produced a positive reward.

TRACE used 70 fewer Calls and USD 0.183249 less formal model cost than Fixed while matching its aggregate reward and pair count. This is descriptive, not a superiority claim: there are only three independent held-out task clusters, both successes are on Ansible, and each strategy has only three Seeds. Cost-aware was cheapest but produced no reward or informative pair. No significance claim is supported.

## Budgets And Cost

| Hard dimension | Formal usage | Global limit | Remaining |
|---|---:|---:|---:|
| Model Calls | 3,081 | 3,240 | 159 |
| Model USD | 2.497627113 | 8.10 | 5.602372887 |
| Accounted wall seconds | 60,257.160 | 486,000 | 425,742.840 |
| Input tokens | 55,595,561 | 315,000,000 | 259,404,439 |
| Output tokens | 2,327,129 | 31,500,000 | 29,172,871 |

The formal figures reconstruct charged shared prefixes, Action increments, and settled usage rather than relying on zero-clamped `remaining_budget`. Five cost-only Action tails were admitted and fully charged: one carried Fixed Action, one new Fixed Action, two Adaptive Actions, and one TRACE Action. No Calls, token, or wall Action overrun was admitted.

Two user interruptions created recovery overhead outside the formal comparison accounting. One Fixed Action 012 model request was repeated before the orphan-attempt identity bug was fixed. The original interrupted job records USD 0.001722690, 41,071 input tokens, and 757 output tokens. Including that known duplicate, actual paid model cost is USD 2.499349803. Cancelled verifier retries incurred time and Sandbox use but no additional model cost. These costs are not hidden in strategy metrics.

## Parallel Execution

The execution-layer scheduler was changed after formal work began; this is another post-hoc operational fact, not an algorithm change. It used one main-thread atomic ledger writer, per-unit reservations, independent output directories and experiment IDs, and read-only shared checkpoints. The final broad batch launched up to 10 configurations, each retaining `max_concurrent_rollouts=2`, for a configured ceiling of 20 concurrent Rollouts. Exact peak live Sandbox telemetry was not retained, so the ceiling must not be reported as an observed peak.

From the earliest formal decision to the last accepted result, elapsed time was 20,541.053 seconds (5h 42m 21s), including the v0.5 segment, two user interruptions, recovery, and verifier retries. Parallel configuration execution substantially overlapped the ten v0.6 continuations.

## Recovery Evidence

The first interruption left completed Actions intact and orphaned Harbor work. Recovery reused complete rollout states and reran Verifiers where possible. A discovered attempt-name bug caused the one duplicate request disclosed above; the fix preserves an orphan's original attempt identity so existing paid artifacts can be discovered. The Fixed seed 20261011 interruption failures, invalid 16/18 interim finals, and decision hashes remain under its local `recovery_evidence/` directory. The accepted final contains 18 completed Actions and no failed Action.

## Limitations

- This comparison is v0.6 revised evidence, not the frozen v0.5 result.
- The protocol revision was decided after observing the v0.5 stop condition.
- Three held-out tasks are too few for robust population-level inference.
- Both observed successes occur on the same task.
- Sandbox CNY is a reference-rate estimate in raw artifacts, not an invoice; image, template, and other cloud costs remain unavailable.
- Exact peak live Sandbox concurrency was not recorded.

## Artifacts

- Protocol: `configs/algorithm-comparison-suite-trace-v0.6.json`
- Local materialization: `runs/formal-comparison-trace-v0.6/materialization_manifest.json`
- Local independent ledger: `runs/formal-comparison-trace-v0.6/execution_ledger.json`
- Local summary: `runs/formal-comparison-trace-v0.6/summary.json`
- Tracked compact evidence: `evidence/formal-comparison-trace-v0.6-summary.json`
- Manifest SHA-256: `2660a2a0640f0edf46ef55068f287d6b829aa16e38e0bfa574c1ce05ba1e8a59`
- Ledger SHA-256: `a175dba9f30f0dd54c93ab952280a20a2152c9d23f0b4fec19f6863d968db68f`
- Summary SHA-256: `2cb35e1f0e338758829146bfb9f82e01fcf284a046b02f97c7b2422f3c107b87`
