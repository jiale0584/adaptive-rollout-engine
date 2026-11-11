# Adaptive Rollout Engine for Agentic RL

**Training-time rollout sampling and exploration optimization for coding agents.**

Adaptive Rollout Engine studies how to spend a fixed agent-execution budget across root rollouts, saved intermediate states, and independent continuations. It does not train a new foundation model and does not claim to introduce a new reinforcement-learning algorithm. The project builds the rollout infrastructure and evidence needed to ask a narrower systems question: **where should the next coding-agent trajectory begin?**

## Why Branch From State?

Conventional root sampling repeatedly pays for the same expensive prefix: repository inspection, dependency discovery, test localization, and early implementation work. It also discards a useful exploration opportunity. Once an agent reaches an informative intermediate state, alternative continuations could test different execution paths without replaying that prefix.

This project makes that intermediate state reusable. A checkpoint binds the Git worktree, untracked files, agent conversation, model usage, task identity, and integrity hashes. Each branch restores the checkpoint in an independent sandbox and resumes the agent rather than rebuilding context with a new prompt.

## Core Capabilities

### 1. Stateful Branching

- Captures staged and unstaged Git patches, untracked files, base commit, Git status, and file hashes.
- Serializes mini-swe-agent messages and runtime state, including consumed calls, cost, elapsed time, and template variables.
- Validates and restores a checkpoint only into a pristine repository at the expected base commit.
- Runs each continuation in an isolated Harbor sandbox, preserving shared prefix identity while allowing independent suffixes.

### 2. Counterfactual Prefix Value Estimation

- Defines prefix value as `V(s, b) = P(verified success | checkpoint state s, remaining budget b)`.
- Extracts checkpoint-visible features only; future patches, rewards, and terminal state are excluded.
- Supports constant and logistic predictors plus exact, budget-matched empirical observations.
- Combines predicted success, historical verified reward, expected suffix cost, and uncertainty in controller scoring.

### 3. Budget-Aware Rollout Allocation

- Selects among `BRANCH`, `CONTINUE`, and `STOP` for checkpoint strategies; Root Uniform uses the same execution and accounting path.
- Reserves calls, model USD, wall time, and token envelopes before concurrent launch, then settles actual usage.
- Dynamically chooses checkpoint depth and continuation state under a fixed action and resource budget.
- Journals action identity before execution and supports bounded retries, artifact reuse, regrade-only recovery, and deterministic cleanup.

## End-to-End Execution Chain

```text
SWE-bench Pro task
        |
        v
Harbor orchestration + mini-swe-agent + DeepSeek
        |
        v
Alibaba Agent Sandbox (isolated rollout / restore)
        |
        v
checkpoint or terminal patch + trajectory + usage
        |
        v
fresh task sandbox + canonical patch replay
        |
        v
Pristine Regrade -> verified reward -> controller observation
```

- **SWE-bench Pro** supplies real repository tasks and task-specific verifiers.
- **Harbor** provides job orchestration and benchmark artifact conventions.
- **mini-swe-agent** is extended with checkpoint serialization and resume semantics.
- **DeepSeek Flash** generates the coding-agent actions used in the formal comparison.
- **Alibaba Agent Sandbox** provides isolated task, continuation, and regrade environments.
- **Pristine Regrade** applies only the captured patch to a fresh task image; infrastructure failures remain `null`, never synthetic reward zero.

## Primary Formal Result

The final three-strategy experiment is the project's primary result: **162 endpoint actions across 3 SWE-bench Pro tasks, 3 seeds, and 3 strategies**.

| Strategy | Verified success | Failure | Success rate | Protocol calls | Protocol model USD |
|---|---:|---:|---:|---:|---:|
| Root Uniform | 9 / 54 | 45 | 16.67% | 645 | 0.552901242 |
| Fixed Branching | 28 / 54 | 26 | 51.85% | 648 | 0.598286040 |
| Success-oriented Adaptive | **30 / 54** | 24 | **55.56%** | 641 | 0.647527098 |

Suite integrity:

- `reward_null`: **0**
- unresolved infrastructure failures: **0**
- duplicate admitted actions: **0**
- missing actions: **0**

Adaptive produced two more verified successes than Fixed Branching, but the gain is small: three tasks and three seeds do not establish statistical superiority. Adaptive also cost USD 0.049241058 more than Fixed under protocol accounting, so it did **not** show a clear dollar-efficiency advantage. These are descriptive results, not a population-level ranking.

### Protocol Accounting vs. Physical Usage

Fixed and Adaptive are each charged the same measured prefix in the comparison ledger, while physical preparation runs that prefix only once per task-seed and reuses it for both strategies.

| Resource | Protocol-accounted | Physical |
|---|---:|---:|
| Model calls | 1,934 | **1,826** |
| Model cost USD | 1.798714380 | **1.713675972** |
| Input tokens | 40,946,877 | 39,468,773 |
| Output tokens | 1,917,899 | 1,823,094 |

Nine shared prefixes used 108 calls and USD 0.085038408. Reuse saved another **108 physical calls and USD 0.085038408** relative to preparing Fixed and Adaptive independently. Sandbox values in the report are reference-rate estimates, not provider invoices; image, template, and other-cloud costs were unavailable.

![Formal three-strategy results](evidence/agentic-rl-three-strategy-v1/strategy-results.svg)

See the [concise formal report](docs/formal-three-strategy-results.md), [machine-readable summary](evidence/agentic-rl-three-strategy-v1/summary.json), and [archive index](evidence/agentic-rl-three-strategy-v1/ARCHIVE_INDEX.md).

## Post-Experiment Scheduling Fix

The 30/54 Adaptive result was produced by the **pre-fix controller**. During the formal run, two branches from one checkpoint could both be launched before the first verified reward returned. Reward ingestion worked, but the sibling decision had already been made, so that reward could not affect it; all selected formal estimates therefore retained `sample_count=0`.

Commit [`abfcfc2`](https://github.com/jiale0584/adaptive-rollout-engine/commit/abfcfc2) fixes the scheduling order:

- only one Adaptive `BRANCH` per checkpoint may be in flight;
- different checkpoints can still execute concurrently;
- verified reward is ingested before that checkpoint becomes branch-eligible again;
- the integration regression verifies that `sample_count` becomes `1` and enters controller scoring.

This post-fix behavior has local regression evidence only. The large real three-strategy comparison was **not rerun**, so the 30/54 result must not be attributed to the fixed online-update behavior.

## Architecture

| Module | Responsibility |
|---|---|
| `checkpoint.py` | Capture and validate repository plus agent checkpoint artifacts |
| `restore.py` | Restore validated Git state into a pristine checkout |
| `checkpoint_agent.py` | Serialize conversation/runtime state and resume without rebuilding the prompt |
| `features.py` / `estimator.py` | Leakage-safe feature extraction and constant/logistic prediction |
| `budget_estimator.py` | Budget-matched empirical estimates and online verified-reward ingestion |
| `controller.py` | Fixed and adaptive `BRANCH` / `CONTINUE` / `STOP` decisions |
| `controller_runtime.py` | Candidate lifecycle, reservations, concurrency, recovery, lineage, and settlement |
| `runner.py` | Rollout execution, checkpoint continuation, artifact validation, and pristine regrade |
| `harbor_agent.py` / `alibaba_e2b.py` | Harbor and Alibaba Agent Sandbox integration |

The [portfolio case study](docs/portfolio-case-study.md) covers the implementation and engineering incidents in detail. The [architecture overview](docs/architecture-overview.md) documents module and trust boundaries.

## Reproducibility And Safety

- Formal task, seed, strategy, model, budget, and checkpoint settings are frozen in [`configs/agentic-rl-three-strategy-v1.json`](configs/agentic-rl-three-strategy-v1.json).
- Protocol, estimator, checkpoint inventory, suite, and source-file SHA-256 values are recorded in the public evidence bundle.
- Raw trajectories, Sandbox artifacts, logs, and environment files remain local under `runs/agentic-rl-three-strategy-v1/` and are excluded by `.gitignore`.
- Secrets are loaded from repository-external environment files and are never part of tracked experiment configs.
- No paid command is required to inspect the published result.

Requires Python **3.11+** and [uv](https://docs.astral.sh/uv/). Install the locked dependencies first (network access is needed unless cached), then run the local fixture tests:

```bash
uv sync --frozen
uv run python -m unittest discover -s tests -v
```

The historical raw-usage audit is skipped when its original controller results are absent; the published historical manifest alone is not the raw experiment data. The remaining fixture tests do not require model inference, cloud credentials, or GPU training.

Full cloud reproduction additionally requires the SWE-bench Pro task images and verifier assets, Harbor **0.24.0**, E2B SDK **2.31.0** in the Harbor environment, a configured Sandbox provider, and paid model/Sandbox access. Harbor and provider setup are external to `uv.lock`; see the [integration guide](docs/alibaba-agent-sandbox.md). The published summaries are sufficient to review the results without these services.

Use [`.env.example`](.env.example) as a name-only template for a repository-external `~/secrets.env`; code reads credentials through environment variables. The [publication notes](docs/publication-review.md) describe historical hashes and the reviewed release scope.

## Historical Research Record

The earlier [v0.7.1-r3 five-strategy study](docs/formal-comparison-trace-v0.7.1-r3-results.md) remains available as a separate historical research record. It covers TRACE-style and Cost-aware contrastive allocation over a larger post-hoc admitted set. Its tasks, action totals, estimator conditions, and conclusions must not be pooled with the final three-strategy experiment.

## Scope And Claim Boundary

This repository demonstrates stateful rollout generation, counterfactual prefix evaluation, and budget-aware exploration infrastructure. It does **not** demonstrate PPO, GRPO, or other policy-parameter training; downstream RL improvement was not measured; and no strategy is claimed to be statistically superior.
