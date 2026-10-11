# Adaptive Rollout Engine: Portfolio Case Study

## Project Summary

Adaptive Rollout Engine is an experimental systems project for evaluating how a coding-agent budget should be allocated across pristine starts, prepared checkpoints, continued trajectories, and contrastive branches. It combines frozen protocols, stateful online control, isolated cloud sandboxes, reproducible patch replay, durable recovery, and strict post-run admission.

Project positioning: **Agentic RL Training-time Rollout Sampling and Exploration Optimization.**

The project evaluates inference-time strategies. It performs **no RL parameter training**, and the completed evidence supports **no algorithm superiority claim**.

## Problem

A coding-agent benchmark normally reports whether one complete run solved a task. That is insufficient for allocation research. The harder questions are:

- Should another rollout start from the repository root or a partially completed state?
- Which checkpoint should receive scarce calls, tokens, wall time, and model spend?
- Can sibling outcomes form useful success-failure contrasts without leaking future rewards?
- Can dozens of concurrent, stateful experiments, and hundreds of paid actions overall, survive interruption without uncontrolled duplicate work?
- Can a result be trusted when the execution worktree, patch replay environment, and verifier have different repository semantics?

The core engineering problem was therefore not only scheduling agents. It was building an evidence chain in which protocol identity, state identity, costs, patches, rewards, failures, and exclusions remain auditable.

## Technical Decisions

### Freeze Before Execution

Tasks, seeds, strategies, model settings, checkpoint depths, budgets, and estimator evidence are fixed in versioned JSON before evaluation rewards are observed. Materialization hashes checkpoint inventories and unit specifications so execution cannot silently drift from experimental intent.

### Use Checkpoints As First-Class State

Checkpoints contain repository state, untracked files, conversation history, and consumed budget. Branches restore into fresh sandboxes. `CONTINUE` is legal only from a checkpoint emitted by a completed segment, making state transitions explicit rather than approximating continuation with a new prompt.

### Separate Policy From Execution

Fixed, Adaptive, TRACE-style, and Cost-aware controllers select actions through a common interface. The runtime owns reservations, concurrency, retries, Harbor jobs, cleanup, observation order, and accounting. This keeps infrastructure differences from becoming strategy differences.

### Reserve Before Launch

Each in-flight action reserves calls, model cost, wall time, and token envelopes. Only the scheduler thread mutates budget and candidate state. Workers return observations, after which reservations are replaced with actual settled usage. This permits bounded parallelism without oversubscribing a unit budget.

### Regrade Patches Pristinely

The rollout environment is not trusted to provide the final label. The engine captures a canonical patch and replays it in a fresh task image after repository normalization. Patch application, verifier startup, and numeric reward are independently checked. Infrastructure failures are not reward-zero samples.

### Make Recovery Idempotent Where Possible

Decisions are journaled before launch, and complete rollout artifacts are bound to stable action identities and patch hashes. A verifier retry reuses the paid rollout. Ambiguous interrupted Root work is retained and not automatically repeated. Atomic ledgers preserve completed and failed evidence across restarts.

### Validate From Events, Not Balances

Final admission reconstructs usage from prefixes, observations, retries, and failed settlements instead of trusting a zero-clamped remaining balance. Identity, action count, task coverage, strategy-specific distributions, hard budgets, and infrastructure status must all pass.

## Architecture At A Glance

```text
frozen protocol -> materialized suites -> bounded coordinator
                                           |
                                           v
                                    online controller
                               ROOT / BRANCH / CONTINUE
                                           |
                                           v
                              Harbor + Alibaba Sandbox
                                           |
                                           v
                              patch + state + trajectory
                                           |
                                           v
                         normalize + pristine replay + verify
                                           |
                                           v
                          observation tree + metrics + validator
```

See `docs/architecture-overview.md` for the module and trust-boundary detail.

## v0.7.1-r3 Evidence

The audited r3 admissible set contains:

- 120 completed and admitted strategy-seed configurations out of 135; the other 15 are preserved b04 infrastructure/validation failures, not reward-zero outcomes.
- 22 tasks from 10 repositories, crossed with three seeds and five strategies.
- 1,980 admitted actions.
- 426 successful actions and 1,554 failed actions.
- 174 strict grouped success-failure pairs.

Each strategy contributes the same number of actions to the valid crossed set. Results are grouped by exact root or checkpoint state; an action is not treated as an independent task. Failed infrastructure work and rejected b04 units remain preserved outside the admissible totals.

The complete paired analysis covers these 22 tasks from 10 repositories across three seeds. It is a post-hoc, non-preregistered analysis, not a full 28-task comparison; the separate, completed historical v0.6 formal experiment remains outside the r3 totals.

## Honest Algorithm Findings

The five strategies exhibited different descriptive profiles rather than a single winner. Success-oriented Adaptive and Fixed Branching produced the largest successful-action totals, while Root Uniform produced the largest grouped success-failure-pair total. Cost-aware's observed reward exceeded Root's with both task- and repository-cluster bootstrap intervals excluding zero, but no post-hoc repository sign comparison survived multiplicity correction. TRACE-style and Cost-aware Contrastive therefore did not establish general superiority over the simpler baselines.

Those observations are not an algorithm ranking. Tasks are heterogeneous, actions within a task are dependent, multiple tasks share repositories, grouped-pair yield and raw successes measure different behavior, and the b04 exclusion reduced the complete comparison set. A repository-cluster sensitivity found that no post-hoc sign-flip comparison survived within-metric Holm correction. No statistical or causal superiority conclusion is claimed.

### Estimator Cold Start

The adaptive estimator used only hash-pinned development records. The r3 evaluation tasks and generated checkpoint fingerprints were unseen, so estimates fell back to a global constant cold start rather than task/checkpoint-specific evidence. Adaptive decisions still used uncertainty, checkpoint-visible features, and cost terms, but their probability component was not calibrated for these evaluation states.

This is a central limitation, not a footnote. The run evaluates the controller and fallback behavior more strongly than it evaluates a learned state-value ranking. No evaluation reward was used to train parameters online.

## b04 Integrity Incident

Suite `v0.7-b04` contained a tracked Tutanota symlink at `app-android/app/src/main/assets/tutanota` whose target changed during image construction. Patch capture emitted a valid Git symlink Patch, but the fresh regrade image already contained the same tracked drift, so replay interpreted the Patch as reversed and failed to match the index. Regrade retries could not establish a trustworthy label; downstream units either failed execution or failed the completed-action validator.

The response was to preserve all paid artifacts and ledger entries, classify the issue as infrastructure rather than task failure, and omit the entire three-task suite from the valid five-strategy comparison. This is why r3 reports 22 tasks and 120 valid configurations rather than treating broken regrades as negative rewards. The incident demonstrated that Git object type and repository normalization belong inside the benchmark trust boundary.

## v0.6 Historical Result

v0.6 is a separate, completed historical formal experiment, not part of the r3 totals. It was a post-hoc budget-semantics revision and continuation of the stopped v0.5 experiment. It retained three held-out tasks, three seeds, five strategies, the model, sampling policy, checkpoints, verifier, and action budgets.

Fixed Branching and TRACE each observed one success and one success-failure pair, both on Ansible. TRACE used fewer calls and less model cost than Fixed in that historical run, while Cost-aware was cheapest and produced no positive reward or pair. With only three independent tasks and both successes on one task, v0.6 supports no significance or superiority claim. Its protocol, artifacts, costs, and limitations remain reported separately in `docs/formal-comparison-trace-v0.6-results.md`.

## Engineering Outcomes

- Built a two-level bounded scheduler with per-action reservations and single-writer state mutation.
- Implemented reproducible root, branch, and continuation semantics over hashed repository and conversation checkpoints.
- Added durable action journals, artifact reuse, regrade-only recovery, and conservative handling of ambiguous paid work.
- Integrated Harbor with Alibaba Agent Sandbox through a provider adapter while retaining independent patch verification.
- Defined strict result admission across identity, action distribution, infrastructure status, and five hard budget dimensions.
- Preserved invalid and interrupted experiments as evidence instead of rewriting them into clean-looking benchmark results.

## Resume Project Description

### 中文

**Adaptive Rollout Engine | Agentic RL 训练时 Rollout 采样与探索优化**

- 设计并实现 Stateful Rollout Trees，将 Git 仓库、Agent 对话和预算状态保存为可校验 Checkpoint，并在 Harbor + Alibaba Agent Sandbox 中创建独立 Continuation，复用共享前缀而不重复执行。
- 在统一执行链中实现 TRACE-style 对比采样与预算感知分配，配套原子账本、并行预算预留、崩溃恢复和 Pristine Regrade，严格区分任务失败与基础设施失败。
- 完成五策略正式比较；v0.7.1-r3 的 135 个配置中 120 个通过严格准入，形成覆盖 22 个任务、10 个仓库、3 个 Seed 的完整配对分析，共计 1,980 个动作和 174 个 Success-Failure Pairs。
- 审计显示 Root 的 Pair 效率最高，TRACE/Cost-aware 未证明普遍优势，且 Estimator 在正式评估中始终使用 `4/9` constant cold-start；项目不包含 PPO、GRPO 或其他参数训练。

### English

- Built stateful rollout trees that restore repository, conversation, and budget checkpoints into independent Harbor + Alibaba Agent Sandbox continuations, avoiding replay of shared prefixes.
- Implemented TRACE-style contrastive sampling and budget-aware allocation behind one runtime with pristine regrade, hash-bound lineage, and explicit separation of task failure from infrastructure failure.
- Built bounded parallel scheduling with calls, cost, wall-time, and token reservations; atomic ledgers, crash recovery, and regrade-only reuse prevented uncontrolled duplication of completed paid work.
- Reported a post-hoc, non-preregistered audit in which 120 of 135 configurations passed strict admission, yielding a complete five-strategy paired comparison across 22 tasks, 10 repositories, three seeds, 1,980 actions, and 174 grouped success-failure pairs.

## Two-Minute Interview Narrative

I built Adaptive Rollout Engine to study where a coding-agent budget should go, not just whether one monolithic run succeeds. The system can start at a pristine repository, branch from a saved checkpoint, or continue from a checkpoint produced by an earlier segment. Five allocation strategies share the same execution and accounting runtime so policy differences are not confounded with infrastructure differences.

The difficult part was evidence integrity. I froze task, seed, model, budget, and estimator inputs before execution; hashed materialized unit identities; reserved five budget dimensions before launching concurrent work; and persisted actions before sending paid requests. Every rollout ran through Harbor on Alibaba Agent Sandbox, exported a canonical patch, and was regraded in a fresh environment. A strict validator reconstructed usage and rejected incomplete or infrastructure-contaminated units.

The audited r3 set completed and admitted 120 of 135 configurations over 22 tasks, 10 repositories, three seeds, and five strategies: 1,980 actions, 426 successes, 1,554 failures, and 174 grouped success-failure pairs. The strongest lesson was methodological. A Tutanota symlink broke pristine patch replay for b04, so I retained those artifacts as infrastructure failures and excluded the whole suite rather than calling them task failures. The results show different strategy tradeoffs, but I make no algorithm superiority claim. There was no RL parameter training, and every formal evaluation-state estimate used the global constant cold-start fallback.

## Deep-Dive Interview Narrative

The project began with a counterfactual question: given a partially completed coding trajectory and a fixed resource envelope, should the system branch, continue, start over, or stop? Answering that requires stateful execution and comparable labels. A prompt snapshot is not enough, so the checkpoint format captures Git base identity, staged and unstaged patches, untracked files, conversation state, and model budget state, all protected by hashes.

Experiment construction is separate from execution. A frozen master protocol is expanded into suite protocols, validated checkpoint inventories, and strategy-seed configs. Unit-spec and suite hashes bind those artifacts. A multisuite coordinator owns atomic central and suite ledgers, while each controller owns a bounded worker pool. The scheduler reserves calls, model USD, wall time, input tokens, and output tokens before launch. Workers never mutate policy state; completed observations return to the scheduler, which settles actual usage and exposes new continuation states.

Root, Fixed, Adaptive, TRACE-style, and Cost-aware strategies use the same Harbor and recovery path. TRACE uses a two-stage barrier: balanced root rollouts first, then valid internal prefixes are extracted and allocated locally. Trees retain parent fingerprints and reward provenance so matched terminal factual suffixes are not confused with newly verified endpoint rewards.

The model's worktree is untrusted. The runner requires trajectory, phase, patch, and budget artifacts, persists their identity, then starts a fresh replay job. Repository normalization, patch application, verifier command availability, and numeric reward are all gates. This enabled regrade-only recovery when rollout work was already paid.

The main incident was b04. Tutanota had a tracked symlink that patch replay treated like a normal file. Replay failed against the pristine index, retries could not create valid labels, and strict completed-action validation rejected the units. Rather than patch the data or map infrastructure failure to zero, I retained all 15 affected strategy-seed records and excluded the complete suite from comparative claims. The final audited set completed and admitted 120 of 135 configurations, forming the complete paired analysis over 22 tasks, 10 repositories, and three seeds; the 15 b04 configurations remain historical infrastructure/validation failures rather than reward-zero outcomes.

Algorithmically, the run was descriptive. Success-oriented Adaptive and Fixed produced more successful actions, while Root Uniform produced more grouped contrast pairs. The sophisticated contrastive methods did not establish superiority. The adaptive estimator also faced unseen evaluation checkpoints and used a global constant cold start, so the run says more about robust online allocation infrastructure than calibrated value prediction. There was no RL parameter training.

## Likely Interview Questions

### Why not count an infrastructure failure as reward zero?

Reward zero means the agent produced a validly graded unsuccessful solution. A failed restore, patch replay, missing toolchain, or non-numeric verifier result provides no task-performance label. Mixing the two biases strategy comparisons toward whichever path triggers more infrastructure faults.

### Why exclude all of b04 instead of only Tutanota?

The comparison is crossed by task, strategy, and seed inside frozen suites. b04 could not provide the complete five-strategy evidence block. Keeping only convenient units would create a post-outcome comparison set. The artifacts remain available, but the suite is outside the admissible r3 totals.

### How did you avoid duplicate paid work after interruption?

The controller persisted action identity before launch and wrote durable rollout state after validating complete artifacts. Recovery reused the same Harbor identity and patch hash; if only regrade was missing, it reran regrade. Ambiguous Root launches were not automatically repeated, and partial usage was charged conservatively.

### How did concurrency remain budget-safe?

The scheduler subtracted both settled usage and full in-flight reservations before selecting another action. Only one thread mutated budget and policy state. The multisuite layer independently bounded active configurations and could reduce concurrency under resource pressure.

### What makes checkpoint continuation reproducible?

The checkpoint binds base commit, repository deltas, untracked files, agent messages, model usage, task, run, and step. Restore validates every file hash, requires the expected Git base, and rejects a non-pristine target or unsafe archive path.

### What did the estimator actually learn?

It used hash-pinned development observations to form a smoothed empirical baseline and exact or cross-budget estimates when evidence existed. For r3 evaluation states, checkpoint-specific support was absent, so the relevant limitation was global constant cold start. It was not updated from evaluation rewards.

### Is this reinforcement learning?

No. The system computes RL-oriented contrast proxies and evaluates online allocation rules, but it does not optimize policy or value-network parameters. There was no RL parameter training.

### Which strategy won?

None can be claimed as superior. Different strategies led on different descriptive metrics, the estimator was cold-started on evaluation states, outcomes are clustered by task, and one complete suite was excluded for infrastructure integrity.

### Why use pristine regrade after Harbor already verified the rollout?

The rollout worktree may contain setup residue, runtime artifacts, or state that is absent from a clean checkout. Replaying only the captured patch tests whether the proposed change is portable and sufficient. The b04 symlink incident showed why this second boundary matters.

## Claim Boundaries

Safe claims:

- The engine executed and strictly admitted 120 configurations over 22 tasks, three seeds, and five strategies in r3.
- The valid set contains 1,980 actions, 426 successes, 1,554 failures, and 174 strict grouped success-failure pairs.
- The architecture supports stateful root, branch, and continuation execution with bounded concurrency, durable recovery, pristine regrade, and strict budget validation.
- b04 was excluded because symlink replay prevented trustworthy pristine labels; its failures remain preserved.
- Strategy profiles differed descriptively, and estimator cold start limited adaptive interpretation.

Claims not supported:

- Any claim that PPO, GRPO, or other RL parameter training occurred.
- No strategy is proven superior.
- The action-level success fraction is not a population task success rate.
- The 1,980 actions are not 1,980 independent samples.
- Grouped success-failure pairs are training-signal proxies, not measured downstream RL improvement.
- The estimator is not demonstrated to be calibrated on r3 tasks or generated checkpoints.
- v0.6 must not be merged with r3 as if it were one preplanned experiment.
- Invalid b04 work must not be reported as reward-zero task performance.
