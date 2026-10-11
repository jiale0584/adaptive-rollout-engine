# Architecture Overview

## Purpose

Adaptive Rollout Engine evaluates budgeted coding-agent allocation strategies over reproducible repository states. It freezes experimental intent before reward observation, executes independent root or checkpoint rollouts, regrades exported patches in pristine environments, and admits only results that pass identity, completeness, budget, and infrastructure checks.

The engine performs inference-time allocation. It does **not** train reinforcement-learning parameters.

## End-To-End Flow

```text
frozen protocol
    |
    v
checkpoint preparation + materialization
    |
    v
multisuite coordinator
    |
    v
strategy controller
    |
    +--> ROOT: pristine repository rollout
    |
    +--> BRANCH: independent restore from a prepared checkpoint
    |
    +--> CONTINUE: restore from a checkpoint produced by a completed action
    |
    v
Harbor job -> Alibaba Agent Sandbox -> model and tools
    |
    v
canonical patch + trajectory + budget state + checkpoint artifacts
    |
    v
repository normalization -> patch replay -> pristine verifier
    |
    v
observation + trajectory tree + resource accounting + RL-oriented proxies
    |
    v
strict unit validation -> suite ledger -> admissible comparison
```

## Protocol And Materialization

The protocol is the experiment's immutable control plane. It fixes tasks, three seeds, five strategies, model and sampling settings, checkpoint steps, action limits, hard unit budgets, estimator evidence, and concurrency. Hashes bind amendments to their parent protocol and bind materialized units to checkpoint inventories and execution specifications.

`expanded_experiment.py` validates the expanded master, prepares task environments and checkpoints, writes one protocol per suite, and materializes suite manifests and controller configurations. `comparison_suite.py` verifies every prepared checkpoint before emitting a unit: task and step identity, common source run, model and sampling settings, budget state, paths, and file hashes must match the frozen protocol.

Materialization separates intent from execution:

```text
master protocol
    -> suite protocol
        -> validated checkpoint inventory
            -> strategy-seed config
                -> unit-spec hash
                    -> suite hash
```

Changing an output path does not change policy semantics, but changing a task, action plan, budget, estimator input, or checkpoint identity does.

## Multisuite Coordination

`multisuite.py` coordinates independent suites without pooling their budgets. It requires unique suite IDs, global unit IDs, output directories, manifests, and checkpoint inventories. A process lock prevents two coordinators from mutating the same state directory.

The central ledger is written atomically by the coordinator. Per-suite ledgers mirror unit state while preserving suite-local hard budgets. Existing results are validated before they are marked complete; failed or invalid historical work is retained rather than silently rerun or relabeled.

The coordinator admits at most the configured number of active strategy-seed configurations. Each controller separately enforces its own rollout concurrency. Resource-pressure signatures can reduce future coordinator concurrency, but backoff cannot transfer budget, alter a strategy decision, or turn an invalid unit into a valid one.

## Controller And Stateful Branching

`controller_runtime.py` owns online state. Legal actions are:

- `ROOT`: start from the task's pristine repository and pay the full rollout cost.
- `BRANCH`: independently restore an original prepared checkpoint in a fresh sandbox.
- `CONTINUE`: restore the exact final checkpoint produced by a completed unsuccessful segment.
- `STOP`: launch no work.

The scheduler is stateful but reward-safe. It exposes `CONTINUE` only after the predecessor checkpoint exists and validates. Strategy decisions see completed observations and current reservations, never rewards from in-flight actions. Every action receives a distinct decision index, branch ID, experiment identity, Harbor job, state file, parent node, and contrast group.

Fixed plans replay a declared allocation. Success-oriented Adaptive scores legal checkpoint actions from a smoothed empirical estimator, uncertainty, checkpoint-visible features, continuation value, and expected cost. TRACE-style and Cost-aware Contrastive use a root barrier followed by root-local prefix extraction and allocation. Prefix rewards are grouped by exact parent state; checkpoints are not pooled merely because they belong to the same task.

## Budgets, Concurrency, And Recovery

Calls, model USD, wall time, input tokens, and output tokens are the hard accounting dimensions. Before launch, the controller reserves a full action envelope:

```text
available = initial budget - settled usage - in-flight reservations
```

After completion it releases the reservation and settles actual usage. Shared checkpoint prefixes are deduplicated by task and source run. Provider USD stopping is checked at request boundaries, so an allowed final request may create a recorded cost-only tail; calls, tokens, and wall dimensions remain strict under the revised protocol semantics.

Concurrency is bounded at two levels:

- The multisuite coordinator limits active strategy-seed configurations.
- Each controller limits active rollout workers and serializes mutation of decisions, candidate history, reservations, and remaining budget.

Recovery favors reuse over duplication. Decisions are persisted before launch. Completed action files are loaded on restart. A durable rollout state binds task, branch, experiment, checkpoint fingerprint, Harbor job, and patch hash. If rollout artifacts are complete but regrade failed, recovery reruns only pristine regrade. An interrupted Root launch with ambiguous paid work is not automatically repeated. Failed-attempt spend and wall overhead remain accounted, and conservative reservations are charged when exact partial usage cannot be recovered.

## Harbor, Sandbox, And Patch Capture

`runner.py` invokes Harbor with an explicit sandbox provider. `alibaba_e2b.py` adapts Harbor's E2B environment to Alibaba Agent Sandbox while preserving Harbor artifact handling. Each branch restores repository and agent state into a fresh sandbox; native provider snapshots are not a correctness dependency.

The checkpoint agent records repository base commit, staged and unstaged binary patches, untracked files, conversation state, call and cost state, and file hashes. At rollout completion, the runner requires a parseable trajectory, canonical `model.patch`, phase budget state, and patch hash before creating durable rollout state.

The execution sandbox is not the final label authority. Harbor's rollout verifier is followed by a separate pristine regrade:

```text
execution worktree
    -> canonical patch capture
        -> fresh task image
            -> repository normalization
                -> patch apply
                    -> verifier
                        -> numeric pristine reward
```

Repository normalization must succeed before a non-empty patch is accepted. Patch application must succeed, required verifier commands must exist, and the verifier must return a numeric reward. Empty patches are represented explicitly and graded as no-op replays. Runtime-generated files may be excluded only through an explicit filtered replay path; they are not silently folded into the code patch.

## Observations, Trees, And Metrics

Every completed action becomes an observation containing its origin fingerprint, parent and child nodes, action, reward, incremental calls and tokens, model cost, timing, patch hash, termination reason, and reservation overrun. The controller also persists the information visible when each decision was selected.

The trajectory tree distinguishes prepared roots, extracted or evolved checkpoints, and terminal outcomes. Edges preserve action and contrast-group locality. TRACE's matched terminal factual suffix and a generated checkpoint's verified endpoint reward have different provenance and remain labeled separately.

`rl_metrics.py` computes descriptive reward-contrast proxies: eligible and mixed groups, root and prefix informative groups, success-failure pairs, task success, and cost-normalized pair rates. These are evaluation signals, not evidence of RL training or policy improvement.

## Strict Validation

`comparison_suite.validate_completion` is the admission gate. It checks:

- controller schema and two-stage execution mode;
- suite, unit-spec, experiment, strategy, seed, model, and sampling identities;
- exact completed-action count, zero failed actions, and no unresolved infrastructure failure;
- required task coverage and strategy-specific action distributions;
- reconstructed usage against all hard dimensions;
- reported cost consistency and allowed cost-only tails;
- balanced root and expansion allocation for two-stage TRACE units.

Usage is reconstructed from shared prefixes, observations, retries, and failed settled decisions. Clamped `remaining_budget` is not trusted as the source of truth. A process exit code of zero is therefore insufficient: a result enters the comparison only after strict validation.

## Trust Boundaries

| Boundary | Trusted only after | Failure treatment |
|---|---|---|
| Protocol and amendment | Schema, parent hash, frozen fields | Refuse materialization |
| Prepared checkpoint | Manifest identity and every file hash | Refuse restore or unit creation |
| Model and tool execution | Never trusted as a label source | Capture trajectory and patch |
| Harbor/Sandbox lifecycle | Expected artifacts and experiment identity exist | Record infrastructure failure |
| Patch export | Canonical file and persisted hash match | Refuse recovery or ingestion |
| Pristine regrade | Normalization, apply, command, and numeric reward checks pass | Retry regrade when safely recoverable |
| Controller result | Full strict validator passes | Retain as invalid evidence |
| Suite comparison | All admitted units preserve common protocol identities | Exclude incomplete comparability block |

Secrets cross only into the model client, registry setup, and sandbox provider at runtime. They are not protocol fields or result artifacts. Alibaba's dynamic network controls are not treated as a verified security boundary.

## Module Map

| Module | Responsibility |
|---|---|
| `expanded_experiment.py` | Expanded protocol validation, environment/checkpoint preparation, suite generation |
| `comparison_suite.py` | Checkpoint inventory, materialization, budget audit, strict completion validation |
| `multisuite.py` | Cross-suite scheduling, atomic ledgers, backoff, resume, suite budget checks |
| `controller.py` | Fixed, Adaptive, TRACE-style, and Cost-aware allocation policies |
| `controller_runtime.py` | Stateful scheduler, reservations, decisions, recovery, observations, trees |
| `trace_runtime.py` | Two-stage root barrier, prefix extraction, local contrastive allocation |
| `budget_estimator.py` | Hash-pinned empirical estimates and cold-start fallback |
| `checkpoint.py` / `restore.py` | Repository and agent-state capture, integrity validation, safe restore |
| `harbor_agent.py` | Budgeted root/resume execution and checkpoint production |
| `runner.py` | Harbor launch, artifact validation, patch capture, pristine regrade |
| `alibaba_e2b.py` | Alibaba Agent Sandbox compatibility adapter |
| `ingest.py` | Normalized branch/root records |
| `rl_metrics.py` | Grouped reward-contrast and cost proxies |

## v0.7.1-r3 Audit Boundary

The audited r3 comparison completed and admitted 120 of 135 configurations, forming a complete five-strategy paired analysis over 22 tasks from 10 repositories and three seeds; it is not a full 28-task comparison. It contains 1,980 admitted actions: 426 successes and 1,554 failures, producing 174 strict grouped success-failure pairs. The arithmetic is crossed by task, seed, and strategy; repeated actions are not independent tasks.

The estimator was trained only from hash-pinned development evidence, not r3 evaluation rewards. Evaluation checkpoints were unseen cells and therefore used the global constant cold-start path rather than task/checkpoint-specific calibration. This limits claims about adaptive ranking quality.

There was no PPO, GRPO, or other RL parameter training, and the audit supports no algorithm superiority claim.

## b04 Symlink Incident

Suite `v0.7-b04` exposed a repository-baseline failure in the Tutanota task. Its tracked path `app-android/app/src/main/assets/tutanota` is a symbolic link whose target lost a trailing slash during image construction. Patch capture correctly represented that tracked `120000` symlink change, but the fresh regrade image already contained the same build-induced drift. Applying the valid Patch again therefore looked reversed and failed to match the index.

The failure propagated correctly through the evidence controls: regrade failures remained infrastructure failures, completed-action counts no longer met the frozen unit contract, TRACE root stages could not satisfy committed allocation, and strict validation rejected the affected units. The 15 b04 strategy-seed configurations and their paid artifacts remain in the r3 ledger as failed or failed-validation evidence; they are not converted to reward zero and are not included in the 120 valid configurations. Excluding the whole suite preserves five-strategy comparability for the 22-task audited set.

The incident defines an important trust boundary: a patch is not portable merely because it was captured successfully. Regrade now resets the repository to Git `HEAD` before applying the canonical Patch and refuses to continue if normalization fails. This preserves Git object types, including symlinks, before a reward can enter analysis.
