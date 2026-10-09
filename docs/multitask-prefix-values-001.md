# Multi-Task Prefix Value Foundation

## Scope And Split

This round added real prefix states and one independent 20-call continuation per new development checkpoint. The frozen split was not changed:

- Development: Element, Flipt, NodeBB, OpenLibrary.
- Final evaluation: Ansible, qutebrowser, Vuls.

No paid rollout, checkpoint trajectory, reward, estimator fitting, or Controller tuning was performed on the three evaluation tasks. Their existing images, templates, and empty-patch smoke results were reused without repeating infrastructure preparation. The earlier OpenLibrary Root acceptance was not rerun.

## Prefix Preparation

NodeBB and OpenLibrary ran concurrently, with at most two active prefix jobs. Each task used one real trajectory to capture Steps 3, 7, and 12 rather than rerunning the task root for each depth. Both trajectories reached the requested Step 12 `CheckpointPause` normally.

| Task | Base commit | Source run | Step | Input / cached / output tokens | Prefix cost | Fingerprint |
|---|---|---|---:|---:|---:|---|
| NodeBB | `7f48edc02aa68c547d96ad7d6432ff8c1e359742` | `multitask-prefix-001-nodebb` | 3 | 7,020 / 3,840 / 353 | `$0.000700320` | `585645101a39...` |
| NodeBB | same | same | 7 | 36,634 / 25,728 / 785 | `$0.002184084` | `9939c6e7a339...` |
| NodeBB | same | same | 12 | 98,917 / 86,144 / 2,138 | `$0.003457182` | `f2fdd70b3db5...` |
| OpenLibrary | `c9795319b19c60e884f34df3eaf7e3e7f2bfd58c` | `multitask-prefix-001-openlibrary` | 3 | 16,336 / 7,680 / 489 | `$0.001614840` | `35462576214f...` |
| OpenLibrary | same | same | 7 | 99,106 / 76,160 / 1,162 | `$0.004367580` | `5ca8d1a732ca...` |
| OpenLibrary | same | same | 12 | 293,568 / 251,392 / 5,911 | `$0.010627176` | `62b9b211e2ec...` |

The two physical 12-call prefixes cost `$0.014084358`, used 24 model calls, and consumed 392,485 input, 337,536 cached, and 8,049 output tokens. Their Harbor wall spans totaled about 114.91 seconds. Every checkpoint contains a hash-validated Agent message history, repository patches and untracked archive, runtime budget state, source run identity, and base commit.

## Restore Correction

The first NodeBB continuation attempt made no model call because Redis created untracked AOF files before checkpoint restore. The strict restore precondition rejected that fresh sandbox. Sandbox restore now explicitly resets a verified base-commit target before replay while direct `restore_repository` calls remain strict by default.

The first completed NodeBB rollout then exposed the corresponding regrade issue: runtime AOF files were included in the full patch and collided with files created in the pristine regrade image. Future Agent runs exclude untracked files already present at sandbox startup. The already-paid rollout was recovered with a regrade-only replay that explicitly excluded `appendonlydir/**`; its code patch was unchanged and no second model rollout occurred. The failed restore experiment remains under `datasets/multitask-prefix-values-001/` as infrastructure audit evidence and is not a probability sample.

## Independent Continuations

Configuration: `configs/multitask-prefix-values-002.json`

Dataset: `datasets/multitask-prefix-values-002/`

All six records are independently restored continuations with the same model, sampling policy, 20-call limit, `$0.025` pre-request cost limit, 1,800-second wall limit, and fresh pristine regrade. Each checkpoint received exactly one model rollout.

| Task | Step | Calls | Reward | Outcome | Input / cached / output tokens | Model cost | Rollout + regrade wall |
|---|---:|---:|---:|---|---:|---:|---:|
| NodeBB | 3 | 20 | 1.0 | Budget-truncated patch success | 354,369 / 336,512 / 8,914 | `$0.009036486` | 128.68 s |
| NodeBB | 7 | 20 | 1.0 | Budget-truncated patch success | 427,015 / 413,824 / 8,923 | `$0.008573922` | 116.54 s |
| NodeBB | 12 | 20 | 1.0 | Budget-truncated patch success | 486,328 / 475,776 / 12,539 | `$0.010533528` | 143.85 s |
| OpenLibrary | 3 | 20 | 0.0 | Budget-truncated task failure, empty patch | 833,214 / 792,704 / 21,589 | `$0.021408012` | 149.71 s |
| OpenLibrary | 7 | 20 | 0.0 | Budget-truncated task failure, empty patch | 970,743 / 952,192 / 33,019 | `$0.025450626` | 185.68 s |
| OpenLibrary | 12 | 16 | 0.0 | Cost-truncated task failure, non-empty patch | 1,099,857 / 1,090,048 / 34,194 | `$0.025257894` | 185.73 s |

The six valid suffixes used 116 calls, 4,171,526 input, 4,061,056 cached, and 119,178 output tokens for `$0.100260468`. Deduplicated prefix plus suffix model cost was `$0.114344826`, below the `$0.25` round limit and the `$0.04` per-continuation limit. Formal rollout plus final regrade wall totaled 910.19 seconds. Including prefix jobs, the zero-call failed restore, and the failed regrade attempt gives approximately 1,070.07 seconds of measured cloud-job wall, or about `CNY 0.070` at the `CNY 0.234/hour` reference rate. Registry, template-build, storage, and network charges remain unavailable.

All six final records are valid and budget-truncated. There were no natural terminations. The one regrade-only recovery is recorded in attempt history and its original model usage is counted once. Stop-time or intermediate-patch regrades from Sampling 003/004 are not included as independent outcomes.

## Value Estimation

The feature interface remains checkpoint-only. Cross-task-comparable fields include normalized call-budget progress, calls and token/cache usage, conversation and tool counts, tool errors, test invocation/results visible by the checkpoint, patch/status size, and remaining call/cost/wall budget. Raw token counts, task-description length, and tool-output length are available but strongly confounded by repository and prompt size and should be normalized or regularized.

Future information that must never be a feature includes continuation reward, verifier/regrade output, future trajectory messages, suffix termination, final patch, post-checkpoint cost/time, hidden solution files, and any feature or policy selected after seeing held-out rewards. Task ID may be retained for joins and grouped splitting but must not become a predictive feature for held-out evaluation.

Before seeing the new outcomes, the empirical estimator assigned both new tasks the same global cold-start probability `0.46296` with a very wide approximate interval `[0, 0.95161]`. It has no state-similarity transfer mechanism. After one exact observation, the smoothed Step 3 estimates become `0.60417` for NodeBB and `0.35417` for OpenLibrary, but both remain one-sample posteriors with wide uncertainty.

The new two-task-only holdout demonstrates the failure mode directly: training on three all-success NodeBB cells predicts 1.0 for three all-failure OpenLibrary cells, giving validation Brier and ECE of `1.0`; Logistic is unavailable because the training fold has one class. Combining only compatible independent 20-call data from Sampling 004 with this round yields four development tasks, 12 checkpoint outcomes, and 5 successes. One frozen task split produces Logistic validation Brier `0.20138` and ECE `0.38176`, but validation AUROC and ranking remain undefined because the held-out Flipt cells are all failures.

These numbers are diagnostics, not evidence of generalization. Initial cross-task model execution is now possible, but credible ranking/calibration evaluation requires at least five development task groups, both classes across task-level folds, and at least three independent outcomes per checkpoint-budget cell. Five outcomes per cell are preferred before fitting a probability model.

## Frozen Comparison Protocol

`configs/algorithm-comparison-suite.json` v0.3 freezes the next formal Root/Fixed/Adaptive design:

- Final tasks remain Ansible, qutebrowser, and Vuls.
- Three predeclared seeds produce three task-strategy replicates.
- Model, temperature, output cap, Alibaba environment, verifier, and pristine regrade are identical.
- Each complete experiment has 72 calls, `$0.18`, 10,800 seconds, 7,000,000 input tokens, and 700,000 output tokens.
- Root uses a six-entry repeated-candidate plan of 12-call actions and pays every call from the pristine task.
- Fixed/Adaptive each charge one 12-call Step 3/7/12 prefix trajectory per task-seed replicate, then use up to six 10-call actions.
- Prefix preparation is separately bounded at 12 calls, `$0.03`, and 1,800 end-to-end seconds; its measured end-to-end wall is copied into every materialized candidate. A prefix that exceeds any reserved budget dimension invalidates that replicate rather than reducing its six suffix actions.
- Fixed and Adaptive may physically share the same task-seed prefix, but each strategy's accounting charges that prefix once.
- Formal runs do not stop early after success; all strategies follow the same aggregate stop lines.
- Adaptive uses a frozen prior and policy configuration, and hash-validates two committed, minimized development-only evidence files against an explicit task allowlist. Formal Adaptive configs require both controls.
- Primary success is task solved at least once within budget. Secondary metrics cover success per call/dollar, time to first success, valid-outcome rate, model/sandbox cost, and utilization.
- Results are paired by task and seed; all replicates and paired deltas are reported with task-clustered bootstrap intervals.

Sampling 002/003/004 and this dataset are development evidence only. Their different budgets and trajectories cannot replace the matched algorithm comparison. Evaluation rewards remain sealed from estimator fitting, feature selection, threshold tuning, and algorithm changes.

The minimum next execution is to freeze code and estimator artifacts, prepare one Step 3/7/12 prefix trajectory for each evaluation task and seed without using its reward for tuning, then execute the 27 predeclared task-strategy-seed units. If resources do not support all 27 units, the run must be labeled an infrastructure canary rather than a formal comparison.
