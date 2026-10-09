# Sampling 002 Zero-Reward Diagnosis

## Scope

This diagnosis preserves the formal Sampling 002 Canary and Expansion configurations. It analyzes all six existing Canary trajectories and runs two separately identified Step 7 diagnostics with at most 30 suffix calls, one per task. No formal Canary unit was rerun and no Expansion branch was started.

## Confirmed Canary Findings

All six Canary continuations were read-only. None issued a source-writing command, ran a task test, or submitted. Every automatic per-step checkpoint had empty staged and unstaged patches and an empty Git status; every final `model.patch` was also empty. Patch collection stages all repository changes with `git add -A` before exporting a binary diff, so the empty patches reflect unchanged worktrees rather than an extraction or submission defect.

| Task | Step | Suffix calls | Stop condition | Last activity | Result |
|---|---:|---:|---|---|---|
| Element | 3 | 15 | Call limit reached and cost overshot to `$0.020953836` | More dispatcher/store inspection | Empty patch, reward 0 |
| Element | 7 | 15 | Call limit reached | Re-read `SpaceStore.ts` | Empty patch, reward 0 |
| Element | 12 | 12 | Cost overshot to `$0.022397892` before call 13 | Located exact APIs/edit region | Empty patch, reward 0 |
| Flipt | 3 | 15 | Call limit reached | Re-read config tests | Empty patch, reward 0 |
| Flipt | 7 | 15 | Call limit reached | Re-read config tests | Empty patch, reward 0 |
| Flipt | 12 | 15 | Call limit reached | Re-read Git CA schema precedent | Empty patch, reward 0 |

The resumed Agent sets its absolute limits to `checkpoint calls + remaining_api_calls` and `checkpoint cost + remaining_cost_usd`. mini-swe-agent checks `n_calls >= step_limit` or `cost >= cost_limit` before the next request. A final request may therefore overshoot the soft cost limit. This explains why Element Step 12 stopped after only 12 suffix calls, while the other branches reached 15. The dataset's `budget_exceeded.api_calls` uses strict `>` and is false when a branch exactly reaches 15; `termination_reason=LimitsExceeded` and `budget_truncated=true` still classify that case correctly.

The Agent made genuine analytical progress but no repository progress. Element localized the fix to `SpaceStore` and `useStickyRoomList`; its Step 12 branch ended after locating `RoomViewStore.getRoomId()` and the dispatcher hook. Flipt localized Redis TLS construction, configuration fields, validation, and JSON/CUE schemas. Across both tasks, later checkpoints repeatedly rediscovered prefix facts, read overlapping large file ranges, and expanded context instead of switching to implementation. Element suffix contexts grew as high as 40,778 input tokens per request; Flipt reached 40,394. This is evidence of inefficient tool use and late action, not evidence that the prefixes have zero value under every continuation policy.

## Verifier Defect

The original Flipt rollout and pristine-regrade verifiers executed zero Go tests because Alibaba commands did not inherit the image's `/usr/local/go/bin` PATH entry. The task harness still emitted numeric reward `0.0`, so the collector initially accepted a verifier-environment failure as a task failure.

Two fixes close this gap:

1. `AlibabaE2BEnvironment.exec` now prepends `export PATH="/usr/local/go/bin:$PATH"` to every Alibaba command, covering Agent, verifier, and replay execution without replacing the image's remaining PATH.
2. `_validate_regrade_replay` now rejects verifier stderr containing `command not found`. The collector will record such a result as a recoverable `regrade_failure` instead of a valid zero reward.

The first two PATH validation attempts only changed SDK environment variables and did not affect command resolution. The final command-prefix implementation passed end-to-end regrade. This failed-attempt history made no model calls.

After the fix, all three formal Flipt empty patches were regraded without rerunning their paid rollouts. All executed the Go verifier and remained reward `0.0`; the hidden tests fail to build because the required Redis TLS API is absent. The formal zero labels are therefore correct for those unchanged worktrees, although the original pre-fix regrade logs should not be used as verification evidence. Corrected jobs:

- Step 3: `prefix-values-sampling-002-flipt-step-0003-pathfix-validation-001-branch-000-regrade`
- Step 7: `prefix-values-sampling-002-flipt-pathfix-validation-001-branch-000-regrade`
- Step 12: `prefix-values-sampling-002-flipt-step-0012-pathfix-validation-001-branch-000-regrade`

## Limited Budget Diagnostic

The independent configuration is `configs/sampling-002-budget-diagnostic.json`. It uses experiment ID `prefix-values-sampling-002-budget-diagnostic-001`, a separate dataset directory, the two locked Step 7 checkpoints, temperature `0.7`, 30 suffix calls, a `$0.028` pre-request soft cost limit per branch, 1,800 seconds, and no retry. The configured aggregate suffix budget is `$0.056`, leaving headroom below the requested `$0.06` aggregate stop line for final-request overshoot.

| Task | First edit | Calls | Input | Cached | Output | Suffix cost | Patch | Corrected regrade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Element Step 7 | 17 | 27 | 821,796 | 795,776 | 14,779 | `$0.030315456` | 10,106 bytes | 1.0 |
| Flipt Step 7 | 19 | 30 | 858,440 | 835,840 | 12,087 | `$0.026299440` | 6,512 bytes | 1.0 |
| **Total** | | **57** | **1,680,236** | **1,631,616** | **26,866** | **`$0.056614896`** | | |

Both branches remained below the `$0.04` per-branch ceiling, and their measured sum remained below `$0.06`. Checkpoint restore totaled 2.00 seconds. Initial diagnostic rollout wall time was 381.18 seconds and initial regrade wall time was 141.51 seconds.

Element first edited two calls after the formal 15-call allowance ended. It implemented the space-specific room getter and same-rebuild active-index recalculation, then passed its two selected test suites. It stopped on cost after call 27 while adding another test, but both the original verifier and pristine regrade passed with reward `1.0`. This is a valid `budget_truncated_patch_success`, not natural termination.

Flipt first edited four calls after the formal allowance ended. By call 30 it had added Redis TLS configuration, validation, a Redis client constructor, command integration, and JSON/CUE schema changes. It had no budget left to run Go tests or submit. Its initial reward `0.0` was invalid because of the PATH defect. Regrading the exact persisted patch after the fix ran 15 selected test groups, including all four required tests, and returned reward `1.0`. Authoritative corrected artifact:

`~/Projects/SWE-bench_Pro-os/jobs/prefix-values-sampling-002-budget-diagnostic-001-flipt-pathfix-003-branch-000-regrade/`

The historical diagnostic dataset preserves the initial Flipt `0.0`; consumers must pair it with the corrected regrade above rather than treating that historical verifier result as a task label. The corrected branch record is under `datasets/prefix-values-sampling-002-budget-diagnostic-001/pathfix-regrade-003/`.

## Cost And Resources

The only new model cost was the two diagnostic suffixes: `$0.056614896`. Regrade-only PATH validation and formal-label revalidation made no model calls. Initial diagnostic rollout plus regrade sandbox wall time was 522.69 seconds. PATH-fix attempts and corrected formal/diagnostic regrades added 802.51 seconds, for 1,325.20 measured sandbox seconds in this diagnosis. At the published `CNY 0.234/hour` reference rate this is approximately `CNY 0.086`; ACR, template, network, and actual provider-bill amounts remain unavailable. Alibaba reported zero active sandboxes afterward, and existing images/templates were retained.

## Data Semantics

The prefix-value schema distinguishes:

- `natural_terminal_success` and `budget_truncated_patch_success`;
- `task_failure` and `budget_truncated_task_failure`;
- `infrastructure_failure` with stage, recoverability, attempt history, and retry state.

The Canary records correctly identify all six model executions as budget-truncated. The discovered blind spot was a verifier script that converted a missing executable into numeric reward zero; the new regrade validation prevents that known failure signature from entering future datasets.

## Expansion Recommendation

Do not start the frozen 15-call Expansion yet if the research objective is to obtain a non-degenerate target for estimator development. The diagnostic changed the continuation policy and therefore does not replace or relabel formal Canary observations, but it shows that both tasks can produce verified successful patches and that their first edits occurred after calls 15 and 18 respectively. Additional 15-call samples may still estimate the value of the original short-budget policy, but the observed probability is currently zero and repeated read-only truncation makes an all-zero expansion a material risk.

Choose the estimand before the next paid phase:

- To estimate the frozen 15-call policy, keep `sampling-002-expand.json` unchanged, record the corrected verifier provenance, and accept that the result may remain degenerate.
- To study prefix value with enough execution horizon for these tasks, create a separately versioned experiment with a 30-call continuation policy and a predeclared cost cap. Do not modify Sampling 002 or merge these diagnostic labels into it.

Task replacement is not currently justified: both locked tasks succeeded under the longer diagnostic policy. One successful sample per task does not establish that more budget raises success probability. A new crossed, replicated protocol is needed for that comparison.

## Artifact Locations

- Formal Canary data: `datasets/prefix-values-sampling-002/`
- Diagnostic data: `datasets/prefix-values-sampling-002-budget-diagnostic-001/`
- Diagnostic configuration: `configs/sampling-002-budget-diagnostic.json`
- Element diagnostic jobs: `~/Projects/SWE-bench_Pro-os/jobs/prefix-values-sampling-002-budget-diagnostic-001-d99b487200-step-0007-branch-000*/`
- Flipt diagnostic jobs: `~/Projects/SWE-bench_Pro-os/jobs/prefix-values-sampling-002-budget-diagnostic-001-40e5b41942-step-0007-branch-000*/`
- Corrected Flipt diagnostic regrade: `~/Projects/SWE-bench_Pro-os/jobs/prefix-values-sampling-002-budget-diagnostic-001-flipt-pathfix-003-branch-000-regrade/`

Large trajectories and local datasets remain ignored by Git according to the existing artifact policy.
