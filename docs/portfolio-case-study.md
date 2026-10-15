# Adaptive Rollout Engine: Portfolio Case Study

## Project Definition

Adaptive Rollout Engine is a systems project for **Agentic RL training-time rollout sampling and exploration optimization**. It asks how a fixed execution budget should be allocated across fresh coding-agent runs and reusable intermediate states. It does not train a foundation model, introduce a new RL objective, or perform policy-parameter optimization.

The delivered system connects state capture, independent continuation, prefix-value estimation, online allocation, isolated execution, cost accounting, recovery, and pristine verification. The final evidence is a real three-strategy comparison on SWE-bench Pro, not a simulation-only benchmark.

## The Engineering Problem

A conventional coding-agent rollout starts from the repository root. Repeating that process is simple, but expensive prefixes are executed again: the agent reads the task, searches the repository, identifies relevant code, runs diagnostics, and develops an initial plan. Root-only sampling cannot directly ask the counterfactual question: **given the work already completed at this intermediate state, what other continuation might succeed?**

A prompt transcript alone is not enough to branch correctly. The continuation also depends on files already edited, untracked artifacts, the repository base, model-call counters, elapsed budget, template variables, and the exact conversation observed by the agent. If any one of these is missing, the continuation is a reconstruction rather than a branch from the same state.

## Why Stateful Checkpoints Are Necessary

The checkpoint implementation in `src/adaptive_rollout/checkpoint.py` treats state as a verifiable artifact rather than a text summary. `create_checkpoint(...)` records:

- task, run, step, checkpoint reason, and creation metadata;
- Git base commit and repository root identity;
- staged and unstaged patches;
- a tar archive and path list for untracked files;
- Git status at capture time;
- serialized agent state;
- SHA-256 values for every checkpoint file and the manifest fingerprint.

`CheckpointAgent` in `src/adaptive_rollout/checkpoint_agent.py` captures only after a complete model-response, tool-execution, observation cycle. Its serialized runtime includes messages, model-call count, model cost, elapsed time, formatting-error state, and extra template variables. This avoids snapshots in which the agent has proposed a tool call but has not seen its result.

The checkpoint fingerprint gives sibling continuations a shared, auditable prefix identity. It also prevents accidental reuse after state or configuration drift.

## Restore Semantics

Restoration is deliberately stricter than applying a patch in the current working directory.

1. `load_checkpoint(...)` validates the manifest and all bound file hashes.
2. `restore_repository(...)` in `src/adaptive_rollout/restore.py` requires the target checkout to be at the checkpoint's exact base commit.
3. The target must be pristine; existing changes are rejected unless an explicit clean operation is requested.
4. The staged patch is applied to the index, then the unstaged patch is applied to the worktree.
5. Untracked files are restored only after archive membership, duplicate paths, traversal, and symlinked-parent checks pass.
6. `CheckpointAgent.restore_state(...)` reinstates the conversation and accumulated usage, then resets suffix-only timing counters.
7. `resume()` continues from the restored message list without rebuilding initial messages or pretending a new prompt is equivalent to the prior state.

`src/adaptive_rollout/harbor_agent.py` uploads the checkpoint to a fresh Harbor sandbox. The Alibaba compatibility layer in `src/adaptive_rollout/alibaba_e2b.py` maps Harbor's E2B expectations onto Alibaba template and sandbox semantics. Every continuation therefore receives the same prefix state but executes in an isolated environment.

## Why Continuations Are Independent

Independent continuations are essential for counterfactual sampling. Reusing one mutable sandbox would allow one branch's files, processes, caches, or tool side effects to contaminate another branch. Replaying the prefix from root would restore isolation but eliminate the computational saving and can produce a different stochastic prefix.

The system instead restores the same checkpoint into separate sandboxes. Siblings share a content fingerprint, not a running process. Their suffix trajectories, patches, usage, termination reasons, and verified rewards remain separate. A generated `CONTINUE` action is legal only from the final checkpoint emitted by a completed segment, so parent-child lineage is explicit.

## Prefix Value Estimation

The target is:

```text
V(s, b) = P(pristine regrade reward = 1 | checkpoint state s, remaining budget b)
```

### Feature Boundary

`src/adaptive_rollout/features.py` derives numeric features available at the checkpoint: depth, tool activity, message structure, test observations, Git-status indicators, and configured remaining budget. Identity fields are retained for joins but not passed as predictive features. Future patches, continuation outcomes, regrade rewards, and terminal state are excluded.

### Offline Model

`src/adaptive_rollout/estimator.py` defines the common predictor interface. The formal experiment used the hash-pinned logistic model `posthoc-prefix-logistic-v1-full-r3-fixed`. Its model SHA-256 is `08b4a54cb0e7eaa27c8ec460120780760dc34df998cd69c7ca0b315851c21375`.

The estimator evidence and training-task inventory are separate from evaluation tasks. Offline leave-one-repository-out analysis showed predictive association, but also tail overconfidence and incomplete calibration. The runtime therefore records the source, uncertainty, model version, direct sample count, borrowed sample count, and fallback reason for every estimate rather than presenting the probability as ground truth.

### Runtime Query And Update

`SmoothedEmpiricalBudgetEstimator` in `src/adaptive_rollout/budget_estimator.py` receives a `BudgetQuery` containing task identity, checkpoint fingerprint, model, sampling configuration, remaining budget, and checkpoint features.

Its precedence is:

1. exact checkpoint and exact budget observations;
2. checkpoint observations at another budget with reduced evidence weight;
3. logistic checkpoint-feature prediction when features are available;
4. the formal global constant fallback.

For exact observations, the estimator uses a Beta-smoothed posterior. It separately estimates incremental cost from matched evidence or a global per-call fallback. `observe(...)` accepts only binary verified rewards, nonnegative measured usage, and an idempotent observation ID. This is online evidence aggregation, not gradient-based value-model training.

## Adaptive Allocation

`AdaptiveAllocationController` in `src/adaptive_rollout/controller.py` scores each legal candidate using:

```text
predicted success
+ uncertainty exploration bonus
+ cold-start bonus when sample_count == 0
+ checkpoint-readiness feature bonus
+ optional continuation bonus
- expected incremental cost penalty
```

It returns `BRANCH`, `CONTINUE`, or `STOP`. `STOP` is selected when no legal action remains, an aggregate budget cannot fund another segment, the action limit is reached, a configured success condition is met, or the best score falls below threshold. Root Uniform and Fixed Branching use the same runtime and accounting path so strategy comparisons do not silently change execution infrastructure.

`src/adaptive_rollout/controller_runtime.py` materializes candidates, requests estimates, passes the resulting `ControllerContext` to the policy, persists the decision, reserves resources, launches work, validates artifacts, performs regrade, settles actual usage, and then returns the verified observation to the estimator and frontier.

## Concurrency And Budget Safety

The runtime uses a bounded worker pool, but policy and budget mutation stay on the scheduler thread. Before launch, an action reserves its complete envelope for model calls, USD, wall time, input tokens, and output tokens. Candidate selection sees settled usage plus all in-flight reservations, preventing concurrent workers from oversubscribing the aggregate budget.

Completed work replaces its reservation with measured usage. Declared provider request-boundary cost tails are recorded separately from hard non-cost overruns. The formal suite observed three soft cost tails totaling USD 0.005650572 and no hard action-cost or non-cost overrun.

The final scheduling fix, Commit `7bcf44a0d069c13086bfd3e3b0deb8c035435231`, adds a per-checkpoint Adaptive in-flight barrier. One checkpoint cannot launch its second branch until the first branch's verified reward has returned, while branches from different checkpoints remain concurrent.

## Failure, Recovery, And Pristine Regrade

### Durable Execution

Actions are journaled before launch with stable identities. Complete rollout artifacts are tied to patch and action identity. Recovery can reuse a paid rollout and rerun only the verifier when rollout output is already complete. Ambiguous interrupted work is retained rather than automatically duplicated, and partial known usage is charged conservatively.

Failures are classified by stage: rollout execution, artifact retrieval, restore, patch replay, verifier, and accounting. An infrastructure failure has no valid task label and remains `null`; it is never converted to reward zero.

### Pristine Regrade

The rollout worktree is not the final trust boundary. `src/adaptive_rollout/runner.py` captures the canonical patch, starts a fresh task sandbox, normalizes the repository, applies only that patch, checks replay artifacts, runs the SWE-bench Pro verifier, and requires a numeric reward. This tests whether the proposed solution is portable and sufficient without rollout-environment residue.

### Real Incidents And Fixes

- **Missing task images:** Ansible and Teleport images were absent from the target registry. Remote mirror workflows prepared the large images instead of relying on local transfer.
- **Alpine build incompatibility:** Teleport's image could not build `pydantic-core` with the bundled Rust toolchain. The image workflow was changed to install current stable Rust.
- **Concurrent template creation:** First-use Alibaba template creation returned recoverable HTTP 409 responses. Template startup was made retryable and idempotent.
- **Stale Harbor job collision:** Reused job names could resolve old results. The affected attempt was archived and excluded; the clean suite restarted from an empty formal namespace with unique names.
- **Missing template revision on resume:** One resume omitted task-specific template environment configuration. All 17 attempts had zero model calls and zero rewards; the incident was archived and only the unstarted unit was reset.
- **Adaptive sibling launch race:** Two same-checkpoint branches could be in flight before either reward returned. Commit `7bcf44a` serializes same-checkpoint Adaptive branches and adds an integration regression that observes concurrency across checkpoints, no overlap within a checkpoint, `sample_count=1`, and the exact online-observation estimate source.

## Formal Three-Strategy Experiment

The frozen comparison used:

- 3 SWE-bench Pro tasks: Element Web, Ansible, and Teleport;
- 3 seeds: `20261015`, `20261016`, and `20261017`;
- 3 strategies: Root Uniform, Fixed Branching, and Success-oriented Adaptive;
- DeepSeek Flash at temperature `0.7`, maximum output `8192` tokens;
- checkpoints after calls 3, 7, and 12;
- 18 endpoint actions per strategy-seed controller;
- at most 2 concurrent rollouts;
- Pristine Regrade for every admitted reward.

### Results

| Strategy | Verified success | Failure | Protocol calls | Protocol model USD |
|---|---:|---:|---:|---:|
| Root Uniform | 9 / 54 | 45 | 645 | 0.552901242 |
| Fixed Branching | 28 / 54 | 26 | 648 | 0.598286040 |
| Success-oriented Adaptive | 30 / 54 | 24 | 641 | 0.647527098 |

All 162 actions have non-null rewards and the clean suite has no unresolved infrastructure failure. Physical execution used 1,826 model calls and USD 1.713675972. Protocol accounting used 1,934 calls and USD 1.798714380 because the one physically shared prefix per task-seed is charged independently to Fixed and Adaptive. Prefix reuse saved 108 calls and USD 0.085038408 relative to independent preparation.

Adaptive selected 45 `BRANCH` and 9 `CONTINUE` actions. Its checkpoint-depth distribution was Step 3: 21, Step 7: 15, Step 12: 18. This demonstrates state-dependent allocation and real continuation execution.

## What The Experiment Validated

- Stateful checkpoint preparation and independent continuation work across three real repositories.
- Prefix reuse creates measurable physical compute and cost savings without changing protocol charges.
- The logistic estimator produces state-dependent probabilities that alter checkpoint choices.
- The Adaptive controller can redistribute a fixed 18-action seed budget across tasks and depths.
- The full Harbor, mini-swe-agent, DeepSeek, Alibaba Sandbox, artifact recovery, and Pristine Regrade chain can complete with no missing rewards in the clean suite.
- Stateful branching substantially outperformed root-only sampling descriptively in this small experiment.

## What It Did Not Validate

- It did not establish statistical or population-level superiority for Adaptive, Fixed, or Root.
- Adaptive's two-success advantage over Fixed is small, and Adaptive had no clear USD-efficiency advantage.
- It did not validate the calibration of the logistic probabilities on a broad task population.
- It did not test whether generated rollouts improve downstream policy training.
- It did not perform PPO, GRPO, or any other reinforcement-learning parameter update.
- It did not validate the post-fix online reward-update behavior at real comparison scale.

## Version Evidence Boundary

The 162-action experiment used the pre-`7bcf44a` scheduler. Its artifacts show that every selected formal estimate retained `sample_count=0`, despite verified rewards being ingested. The exact runtime Git SHA was not embedded in the formal suite artifacts; the reproducibility anchors that were recorded are the protocol, estimator, checkpoint inventory, suite, per-unit configuration, and source-data hashes. The public archive records this provenance gap rather than inferring a commit.

The post-experiment fix is separately supported by the local integration regression committed in `7bcf44a`. It proves that a returned verified reward updates `sample_count` and controller scoring before another branch from the same checkpoint is chosen. It is not evidence for the reported 30/54 result.

## Representative Engineering Outcomes

- Built rehydratable coding-agent checkpoints spanning Git, conversation, usage, and integrity metadata.
- Implemented independent stateful continuations over Harbor and Alibaba Agent Sandbox with canonical patch replay.
- Integrated a hash-pinned logistic prefix-value model with budget-matched empirical reward and cost updates.
- Built bounded concurrent scheduling with multidimensional reservations, action journals, idempotent observation ingestion, and recovery.
- Completed and audited 162 real endpoint actions with zero null rewards and zero unresolved infrastructure failures in the accepted suite.

## Evidence

- [Formal three-strategy report](formal-three-strategy-results.md)
- [Machine-readable summary](../evidence/agentic-rl-three-strategy-v1/summary.json)
- [Archive and checksum index](../evidence/agentic-rl-three-strategy-v1/ARCHIVE_INDEX.md)
- [Architecture overview](architecture-overview.md)
- [Historical v0.7.1-r3 five-strategy report](formal-comparison-trace-v0.7.1-r3-results.md)
