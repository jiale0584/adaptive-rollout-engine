# Adaptive Rollout Engine for Agentic RL

Adaptive Rollout Engine is a research runtime for optimizing rollout sampling and exploration for agentic RL data collection, without training policy parameters. It is built around:

**Project positioning: Agentic RL Training-time Rollout Sampling and Exploration Optimization.**

- Stateful branching from rehydratable agent checkpoints
- Counterfactual prefix value estimation from real environment outcomes
- Budget-aware fixed, adaptive, and contrastive rollout allocation

The current integration targets SWE-bench Pro V2, Harbor, Modal or Alibaba Agent Sandbox, mini-swe-agent, and DeepSeek Flash. It records repository state, conversation state, runtime budget state, trajectories, patches, rewards, pristine regrades, and cost metadata.

## Status

Implemented:

1. Real SWE-bench Pro V2 baseline with Harbor, Modal, mini-swe-agent, and DeepSeek Flash.
2. Rollout capture and normalized run records with patch, token, cost, reward, and pristine regrade accounting.
3. Rehydratable repository, conversation, and runtime checkpoints across independent sandboxes.
4. Fixed stateful branching from one checkpoint into independent continuations.
5. Counterfactual Prefix Value Dataset collection and checkpoint-level value aggregation.
6. Prefix-only feature extraction, constant/logistic/LLM-critic estimators, and grouped evaluation.
7. Alibaba Agent Sandbox integration through Harbor, including remote ACR image preparation and a real checkpoint/branch/regrade canary.
8. Executable Fixed/Adaptive Budget-Aware Controller with smoothed empirical value estimates, online BRANCH/CONTINUE/STOP decisions, bounded parallel execution, and reserved plus observed budget accounting.
9. Root Sampling through the same Controller budget, retry, cleanup, pristine-regrade, and result path as Fixed and Adaptive.
10. Reproducible Alibaba environment preparation with image-reference provenance, template/sandbox startup, empty-patch verifier smoke checks, and finite cleanup.
11. Four-development-task, matched 20-call Prefix Value evidence with task-group evaluation and a frozen three-strategy held-out comparison protocol.
12. TRACE-style two-stage and cost-aware reward-contrast allocation with exact small-space enumeration, auditable fallback allocation, explicit trajectory lineage, and RL-oriented proxy metrics.

Final r3 status: 120 of 135 v0.7.1-r3 configurations completed and passed admission. The complete paired analysis covers 22 tasks from 10 repositories, three seeds, and five strategies; it is not a full 28-task comparison. The other 15 configurations are preserved b04 infrastructure/validation failures, not reward-zero outcomes. The 1,980 admitted actions produced 426 successes, 1,554 valid task failures, and 174 grouped success-failure pairs. Adaptive and Fixed produced the most successes, while Root produced the most pairs and highest protocol pair efficiency. TRACE and Cost-aware did not establish superiority; all formal evaluation-state estimates used the global constant cold-start path, and no PPO, GRPO, or other RL parameter training occurred. The final paired analysis was post-hoc and not preregistered. v0.6 is a separate, completed historical formal experiment and is not included in these totals.

The first 12-continuation prefix-value pilot is summarized in `docs/pilot-001-summary.md`. It produced six valid all-success outcomes and six infrastructure failures, so its estimator results are explicitly exploratory and do not establish generalization.

The four-development-task evidence, restore incident audit, leakage analysis, and frozen held-out protocol are recorded in `docs/multitask-prefix-values-001.md`.

Not implemented yet: Failure Localization and Counterfactual Recovery.

## Evidence

- [Authoritative TRACE v0.7.1-r3 offline report](docs/formal-comparison-trace-v0.7.1-r3-results.md)
- [Architecture and trust boundaries](docs/architecture-overview.md)
- [Portfolio case study](docs/portfolio-case-study.md)
- [Generated formal result evidence](evidence/expanded-comparison-trace-v0.7.1-r3/)
- [Evidence directory guide](evidence/README.md)

## Architecture

- `checkpoint.py`: captures and validates repository plus agent state.
- `restore.py`: restores a checkpoint into a pristine repository checkout.
- `checkpoint_agent.py`: serializes conversation/runtime state and resumes execution.
- `harbor_agent.py`: thin Harbor adapter that uploads checkpoints into fresh sandboxes.
- `alibaba_e2b.py`: narrow Harbor E2B compatibility adapter for Alibaba template naming, build semantics, and mirrored images.
- `image_refs.py`: deterministic Alibaba-safe image tags shared by the adapter and image workflow.
- `runner.py`: rollout, fixed branching, pristine regrade, and reusable continuation execution.
- `controller_runtime.py`: unified Root/Fixed/Adaptive/Contrastive scheduling, reservations, recovery, tree lineage, and result accounting.
- `contrastive.py`: TRACE root/prefix utilities, exact discrete allocation, and the cost-aware resource extension.
- `rl_metrics.py`: mixed-reward and success/failure-pair training-signal proxy metrics.
- `task_preparation.py`: bounded parallel image/template/sandbox/verifier environment smoke checks.
- `ingest.py`: normalizes Harbor artifacts into run records.
- `dataset.py`: batch continuation collector, resume logic, aggregation, and JSONL export.
- `features.py`: leakage-safe features derived only from checkpoint-visible state.
- `estimator.py`: common predictor interface, constant/logistic baselines, grouped split, and metrics.
- `critic.py`: cached, schema-validated LLM critic baseline with an explicit paid-call budget.

Every continuation in a checkpoint group is restored from the same content fingerprint. The prefix is not rerun. Infrastructure failures remain separate from valid agent outcomes and never become reward zero.

## Setup

Requirements:

- Python 3.11+
- `uv`
- Harbor with either Modal or Alibaba Agent Sandbox configured
- The local `locked_mini_swe` Harbor integration used by the SWE-bench tooling
- A DeepSeek API key loaded outside this repository

Install the package:

```bash
uv sync --frozen
```

Load secrets from a repository-external file. For example:

```bash
set -a
source ~/secrets.env
set +a
```

The rollout commands expect `DEEPSEEK_API_KEY`. Alibaba runs also require `E2B_API_KEY`, `E2B_API_URL`, and `E2B_DOMAIN`. Never add their values to a tracked config.

### Alibaba Agent Sandbox

Harbor 0.24.0 needs its E2B extra pinned to Alibaba's validated SDK version:

```bash
uv pip install \
  --python ~/.local/share/uv/tools/harbor/bin/python \
  'e2b==2.31.0'
```

Alibaba's current Hangzhou endpoints are:

```bash
export E2B_API_URL=https://api.cn-hangzhou.e2b.fc.aliyuncs.com
export E2B_DOMAIN=cn-hangzhou.e2b.fc.aliyuncs.com
```

SWE-bench Pro images must be mirrored to a registry where Alibaba's template builder can push its `envd`-injected result. Set the following only in the external secrets file:

```bash
export ARE_ALIBABA_IMAGE_REGISTRY=registry.cn-hangzhou.aliyuncs.com/NAMESPACE
export ARE_TEMPLATE_REGISTRY_USERNAME=USERNAME
export ARE_TEMPLATE_REGISTRY_PASSWORD=PASSWORD
```

For large task images, use the manual GitHub workflow `mirror-element-image.yml` so image transfer and Agent preinstallation happen on a remote runner rather than the local Mac. Repository secrets `ACR_REGISTRY`, `ACR_USERNAME`, and `ACR_PASSWORD` are required. The local command remains available for smaller images:

```bash
uv run are-prepare-alibaba-images \
  --task instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan \
  --task instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1
```

Use `--sandbox-provider alibaba-e2b` for `are-run`, or set `"sandbox_provider": "alibaba-e2b"` in dataset configs. Modal remains available as `modal`. See `docs/alibaba-agent-sandbox.md` for compatibility and operational details.

Validate task environments without model calls after the images have been mirrored:

```bash
uv run are-prepare-task-environments \
  --config configs/controller-heterogeneous-tasks.json \
  --swebench-root ~/Projects/SWE-bench_Pro-os \
  --output datasets/task-environment-preparation.json
```

This starts a fresh Alibaba sandbox for each task and runs its empty-patch Harbor verifier. Smoke jobs are unique to each preparation run rather than reused across potentially updated image tags. The command uses finite retries and experiment-scoped residual-sandbox cleanup.

## Rollouts

Run a normal rollout:

```bash
uv run are-run \
  --task TASK_ID \
  --model deepseek/deepseek-flash \
  --job-name baseline-001 \
  --swebench-root ~/Projects/SWE-bench_Pro-os \
  --out runs \
  --sandbox-provider modal
```

Create a checkpoint at API call 5 and launch two independent continuations:

```bash
uv run are-run \
  --task TASK_ID \
  --checkpoint-step 5 \
  --branches 2 \
  --job-name branching-001 \
  --swebench-root ~/Projects/SWE-bench_Pro-os \
  --out runs
```

Prepare several nested checkpoints from one prefix without continuation or regrade:

```bash
uv run are-run \
  --task TASK_ID \
  --job-name checkpoint-preparation \
  --out runs/checkpoint-preparation \
  --prepare-checkpoint-steps 3,7,12 \
  --sampling-config '{"temperature":0.7}' \
  --dry-run
```

Remove `--dry-run` only when the paid prefix run is approved. The adapter snapshots every step through the largest requested depth and exports only the requested checkpoints.

## Prefix Value Dataset

Start from `examples/prefix-value-config.example.json`. A configuration provides a task list, checkpoint list per task, continuation count `k`, model, actual model sampling kwargs, per-continuation remaining budgets, and output directory.

```bash
uv run are-collect-prefix-values --config path/to/prefix-values.local.json
```

Validate paths, checkpoint hashes, task identities, branch count, and configured model-cost ceiling without running Harbor:

```bash
uv run are-collect-prefix-values \
  --config path/to/prefix-values.local.json \
  --dry-run
```

Budget keys are optional, but experiments should set them explicitly:

- `remaining_api_calls`: additional model calls after the checkpoint
- `remaining_cost_usd`: additional model cost after the checkpoint; this is a pre-request soft limit, so one final provider request can overshoot and is marked in `budget_exceeded`
- `remaining_wall_seconds`: continuation wall-time limit, reset at restore
- `restore_overhead_cost_usd`: optional externally measured per-restore monetary overhead

`sampling` entries are passed to mini-swe-agent's model kwargs and also recorded verbatim. For example, `temperature` is an actual provider request parameter, not descriptive-only metadata.

The collector writes each branch record atomically below `records/`. On rerun it skips completed records with the same checkpoint fingerprint, model, sampling configuration, and budget. `max_attempts_per_branch` defaults to `2`, so infrastructure retries are finite. A verified rollout-complete state contains the trajectory, canonical patch, phase result, patch hash, and checkpoint/experiment identities. Regrade failures reuse that state and run only pristine replay; incomplete artifacts are marked unrecoverable instead of rerunning or assigning reward zero.

Failure records distinguish `rollout_execution_failure`, `artifact_retrieval_failure`, and `regrade_failure`, and record `recoverable`, `retry_action`, and any known partial accounting. Completed outcomes distinguish natural terminal success, budget-truncated patch success, and task failure. The value target is explicitly `P(pristine_regrade_reward == 1.0 | checkpoint, model, sampling, remaining budget)`.

Build a budget-conditioned table across compatible experiment datasets with:

```bash
uv run are-build-budget-values \
  --dataset datasets/prefix-values-sampling-002 \
  --dataset datasets/prefix-values-sampling-003 \
  --dataset datasets/prefix-values-sampling-004/budget-20 \
  --output datasets/prefix-values-sampling-004/budget-values.jsonl
```

Rows represent `V(s, b) = P(success | checkpoint state s, remaining budget b)` and retain the model, sampling policy, call/cost/time budget, observed reward count, termination outcomes, and actual call/token/cost/time usage. An empirical rate is only a sample statistic; it is not treated as a reliable probability when replication is insufficient.

## Budget-Aware Controller

Run a Root, Fixed, or Adaptive controller with:

```bash
set -a; source ~/secrets.env; set +a
uv run are-run-controller --config configs/controller-acceptance-001.json
```

The controller persists each selected action before launching Harbor and runs up to `max_concurrent_rollouts` independent actions (default `1`). Calls, cost, wall time, and configured token envelopes are reserved before submission and settled against actual usage after pristine regrade. `ROOT` starts from the pristine task and charges every call. `BRANCH` restores the configured checkpoint independently; `CONTINUE` is legal only from the final checkpoint actually produced by a completed segment. All strategies use the same worker pool, verifier, finite retry, experiment-scoped cleanup, and current `are-controller-run-v0.3` accounting path. Historical acceptance artifacts remain `v0.2`. See `docs/parallel-controller-acceptance.md` for real Alibaba acceptance evidence.

### Dataset Files

`continuations.jsonl` contains one record per attempted continuation, including:

```json
{
  "task_id": "task-id",
  "checkpoint_id": "step-0005",
  "branch_id": "branch-000",
  "checkpoint_fingerprint": "sha256...",
  "model": "deepseek/deepseek-flash",
  "sampling_config": {"temperature": 0.7},
  "budget_config": {"remaining_api_calls": 8},
  "status": "completed",
  "outcome": "natural_terminal_success",
  "terminal_reward": 1.0,
  "pristine_regrade_reward": 1.0,
  "value_reward": 1.0,
  "incremental": {
    "api_calls": 6,
    "input_tokens": 120000,
    "output_tokens": 5000,
    "cached_tokens": 110000,
    "cost_usd": 0.006,
    "environment_steps": 6,
    "tool_steps": 9
  },
  "termination_reason": "Submitted",
  "budget_truncated": false,
  "error": null
}
```

`checkpoint_values.jsonl` contains one record per checkpoint. It reports expected and valid sample counts, success count, empirical continuation value, a 95% uncertainty interval, suffix-cost summary, remaining budget, and references to continuation records.

Cost accounting is explicit:

- Shared prefix cost is counted once per checkpoint experiment.
- Incremental continuation costs are summed across valid branches.
- Restore overhead is separate and is `not_metered` unless supplied externally.
- Total experiment cost is `null` when restore overhead is unknown or a failed infrastructure attempt has unobserved cost; measured model cost and unaccounted-attempt count remain available.

`dataset_manifest.json` records the experiment configuration, file references, counts, failure stages, retry limit, and schema version. Host wall time is reported separately for rollout and regrade. Restore, agent, model, and tool timings come from the sandbox phase result; unavailable measurements remain `null`.

## Prefix Value Estimation

Export inference-time features:

```bash
uv run are-extract-prefix-features \
  --dataset datasets/prefix-values-pilot-001
```

`prefix_features.jsonl` contains checkpoint/task identities for joins and a separate numeric `features` mapping. Identity, path, hash, reward, regrade, continuation metrics, future patch, and terminal state are never model features. Optional budget and sampling values have explicit missing indicators.

Run the no-API baselines and evaluation:

```bash
uv run are-evaluate-prefix-values \
  --dataset datasets/prefix-values-pilot-001 \
  --out datasets/prefix-values-pilot-001/evaluation \
  --seed 17 \
  --validation-fraction 0.34
```

Repeat `--dataset` to evaluate compatible formal datasets together while retaining task-group splits. Inputs with duplicate checkpoint identities are rejected.

Outputs:

- `predictions.jsonl`: probability, split, binomial counts, empirical value, uncertainty, checkpoint position, budget, and sampling configuration.
- `metrics.json`: continuation-weighted Brier score, reliability table/ECE, AUROC, checkpoint MSE, and within-task pairwise ranking.
- `models.json`: training-only prevalence or logistic coefficients and normalization.
- `evaluation_manifest.json`: task-group split, seed, estimand, sizes, valid-continuation rate, depth/budget/sampling coverage, and limitations.
- `summary.md`: compact machine-result summary for review.

The constant predictor uses only training outcomes. Logistic regression trains on checkpoint-level binomial counts weighted by valid continuation count. If training has one class or too few checkpoints it is reported as unavailable instead of manufacturing a model. Splits are by `task_group` and default to `task_id`, so checkpoints and continuations from one task cannot cross train/validation boundaries.

The optional LLM critic uses checkpoint-visible messages and remaining budget with prompt version `prefix-critic-v1`. It enforces JSON output, caps output at 256 tokens, retries only within an explicit call budget, and caches by prompt/model/config. It is disabled by default because uncached evaluation is paid:

```bash
uv run are-evaluate-prefix-values \
  --dataset datasets/prefix-values-pilot-001 \
  --out datasets/prefix-values-pilot-001/evaluation-with-critic \
  --include-llm-critic \
  --critic-max-new-calls 8
```

Do not run the critic command without approving its model-call cost. Critic reasons are unverified rationales, not validated failure diagnoses.

## Validation

Run the no-network fixture test:

```bash
uv run python -m unittest discover -s tests -v
```

It verifies checkpoint identity sharing, branch count, reward aggregation, exclusion of infrastructure failures, incremental token/tool accounting, prefix-plus-suffix-plus-restore cost accounting, resumability, feature leakage boundaries, grouped splitting, degenerate metrics, predictor probabilities, and critic caching.

## Roadmap

The next evidence target is replicated development support for task- and checkpoint-specific value and cost estimates, followed by a separately frozen comparison that can test estimator differentiation instead of global cold-start behavior. Any policy-training study and downstream RL evaluation remain separate future work.
