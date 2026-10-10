# TRACE v0.7 Expanded Comparison Admission

Date: 2026-10-10

Status: `FROZEN_PRE_REWARD`

v0.7 adds 27 reward-blind selected SWE-bench Pro tasks in nine independent three-task Suites. It preserves the three v0.6 tasks and all v0.6 identities, raw results, manifests, ledgers, and reports without rewriting them. No TRACE, Cost-aware, Estimator, sampling, model, verifier, Action, or Unit budget parameter changes are admitted.

## Frozen Selection

The ordered 27-task list is frozen in `configs/expanded-comparison-trace-v0.7.json`. Its declared newline-list SHA-256 is `822ebd27d7e1663d5e1715f73a7a188717e24bf0e04a5527261c716d98e85cff`. Selection used only repository, language, static dependency complexity, and expected verifier expense. No new-task rollout, TRACE, or Cost-aware reward was observed.

Each batch contains one Python, one Go, and one JavaScript/TypeScript task. Across all batches there are nine tasks per language family and all 11 repositories in the local 642-task corpus are represented. The three historical evaluation tasks and four Estimator development tasks are excluded.

| Suite | Python | Go | JavaScript/TypeScript |
|---|---|---|---|
| v0.7-b01 | Ansible `106909d` | Teleport `af5e251` | Proton `e7f3f20` |
| v0.7-b02 | Ansible `9a21e24` | Navidrome `b398053` | Element `dae13ac` |
| v0.7-b03 | Ansible `cd473df` | Flipt `6fe76d0` | NodeBB `1ea9481` |
| v0.7-b04 | OpenLibrary `6fdbbee` | Vuls `030b2e0` | Tutanota `f3ffe17` |
| v0.7-b05 | OpenLibrary `798a582` | Navidrome `5573051` | Proton `c5a2089` |
| v0.7-b06 | OpenLibrary `fdbc0d8` | Flipt `524f277` | Element `cf3c899` |
| v0.7-b07 | qutebrowser `8cd0674` | Vuls `cc63a0e` | Tutanota `5181821` |
| v0.7-b08 | qutebrowser `0fc6d11` | Teleport `fb0ab2b` | NodeBB `be43cd2` |
| v0.7-b09 | qutebrowser `85b867f` | Navidrome `3982ba7` | Element `44b9889` |

## Scale And Budgets

- Historical v0.6: 3 tasks, 15 configurations, 45 Task-Strategy-Seed observations, 270 Actions.
- New v0.7: 27 tasks, 135 configurations, 405 Task-Strategy-Seed observations, 2,430 Actions.
- Combined target: 30 independent tasks, 150 configurations, 450 Task-Strategy-Seed observations, 2,700 Actions.
- New formal hard envelope: 29,160 Calls, USD 72.90, 4,374,000 accounted seconds, 2.835B input tokens, and 283.5M output tokens.
- Checkpoint preparation envelope: 972 Calls, USD 2.43, and 145,800 seconds.
- Historical paid model cost plus the new formal and preparation hard envelopes: USD 77.829349803.
- Sandbox CNY is measured and reported separately; no pre-run estimate is represented as an invoice.

## Execution Isolation

Every Suite has an independent protocol, Manifest, Checkpoint inventory, ledger, result tree, and five-dimensional hard budget. The cross-Suite coordinator uses namespaced unit identities, unique experiment IDs, atomic ledgers, validated resume, and globally unique output directories. It admits at most 30 active Strategy-Seed configurations; every configuration retains `max_concurrent_rollouts=2`, for a configured ceiling of 60 Rollouts.

Resource pressure reduces the active configuration limit and records the triggering unit, error, prior limit, and new limit. It does not transfer budget between Suites or alter policy decisions. Exact observed peak concurrency must come from telemetry, not the configured ceiling.

## Execution Order

Images, templates, empty-patch Verifiers, and three-seed Step 3/7/12 Checkpoints are prepared before formal comparison. Suite `v0.7-b01` is the sole first-batch engineering gate. Once its 15 configurations pass the existing validator, the remaining eight Suites proceed without repeated Canary rounds. The hard deadline is 2026-10-12; completed Suites take priority over extending the deadline.

## Analysis Boundary

v0.6 and v0.7-new results are reported separately before any combined descriptive view. Primary analysis is by independent task, strategy, and Seed for Reward, strict Success-Failure Pair count, Pairs/USD, Calls, model cost, Sandbox cost, and shared-prefix accounting. The report emphasizes the number of independent tasks with valid five-strategy comparisons. All negative outcomes, infrastructure failures, retries, and stopped work remain in the evidence.
