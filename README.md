# Adaptive Rollout Engine for Agentic RL

Adaptive Rollout Engine is a research runtime for long-horizon coding agents built around:

- Stateful branching from rehydratable agent checkpoints
- Counterfactual prefix value estimation from real environment outcomes
- Budget-aware rollout allocation (planned)

The current integration targets SWE-bench Pro V2, Harbor/Modal, mini-swe-agent, and DeepSeek Flash. It records repository state, conversation state, runtime budget state, trajectories, patches, rewards, pristine regrades, and cost metadata.

## Status

Implemented:

1. Real SWE-bench Pro V2 baseline with Harbor, Modal, mini-swe-agent, and DeepSeek Flash.
2. Rollout capture and normalized run records with patch, token, cost, reward, and pristine regrade accounting.
3. Rehydratable repository, conversation, and runtime checkpoints across independent sandboxes.
4. Fixed stateful branching from one checkpoint into independent continuations.
5. Counterfactual Prefix Value Dataset collection and checkpoint-level value aggregation.

The prior local Ansible baseline and two fixed branches each received rollout and pristine-regrade reward `1.0`. These are local experiment results, not a broad benchmark claim. Raw runs are intentionally excluded from Git because they contain large trajectories, sandbox artifacts, and local paths.

Not implemented yet:

- Prefix Value Estimator training and calibration metrics
- Adaptive rollout controller
- Failure Localization and Counterfactual Recovery

## Architecture

- `checkpoint.py`: captures and validates repository plus agent state.
- `restore.py`: restores a checkpoint into a pristine repository checkout.
- `checkpoint_agent.py`: serializes conversation/runtime state and resumes execution.
- `harbor_agent.py`: thin Harbor adapter that uploads checkpoints into fresh sandboxes.
- `runner.py`: rollout, fixed branching, pristine regrade, and reusable continuation execution.
- `ingest.py`: normalizes Harbor artifacts into run records.
- `dataset.py`: batch continuation collector, resume logic, aggregation, and JSONL export.

Every continuation in a checkpoint group is restored from the same content fingerprint. The prefix is not rerun. Infrastructure failures remain separate from valid agent outcomes and never become reward zero.

## Setup

Requirements:

- Python 3.11+
- `uv`
- Harbor and Modal configured by the SWE-bench Pro V2 environment
- The local `locked_mini_swe` Harbor integration used by the SWE-bench tooling
- A DeepSeek API key loaded outside this repository

Install the package:

```bash
uv sync --frozen
```

Load secrets from a repository-external file. For example:

```bash
source ~/Projects/secrets.env
```

The rollout commands expect `DEEPSEEK_API_KEY`. Never add its value to a tracked config.

## Rollouts

Run a normal rollout:

```bash
uv run are-run \
  --task TASK_ID \
  --model deepseek/deepseek-flash \
  --job-name baseline-001 \
  --swebench-root ~/Projects/SWE-bench_Pro-os \
  --out runs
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

## Prefix Value Dataset

Start from `examples/prefix-value-config.example.json`. A configuration provides a task list, checkpoint list per task, continuation count `k`, model, actual model sampling kwargs, per-continuation remaining budgets, and output directory.

```bash
uv run are-collect-prefix-values --config path/to/prefix-values.local.json
```

Budget keys are optional, but experiments should set them explicitly:

- `remaining_api_calls`: additional model calls after the checkpoint
- `remaining_cost_usd`: additional model cost after the checkpoint; this is a pre-request soft limit, so one final provider request can overshoot and is marked in `budget_exceeded`
- `remaining_wall_seconds`: continuation wall-time limit, reset at restore
- `restore_overhead_cost_usd`: optional externally measured per-restore monetary overhead

`sampling` entries are passed to mini-swe-agent's model kwargs and also recorded verbatim. For example, `temperature` is an actual provider request parameter, not descriptive-only metadata.

The collector writes each branch record atomically below `records/`. On rerun it skips completed records with the same checkpoint fingerprint, model, sampling configuration, and budget. Infrastructure failures are retried.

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
  "outcome": "success",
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

`dataset_manifest.json` records the experiment configuration, file references, counts, and schema version. The continuation records retain labels and references needed by later calibration, Brier score, AUROC/ranking, failure-localization, and recovery analyses; those analyses are not implemented here.

## Validation

Run the no-network fixture test:

```bash
uv run python -m unittest discover -s tests -v
```

It verifies checkpoint identity sharing, branch count, reward aggregation, exclusion of infrastructure failures, incremental token/tool accounting, prefix-plus-suffix-plus-restore cost accounting, and resumability.

## Roadmap

The next stage is a Prefix Value Estimator consuming `continuations.jsonl` and `checkpoint_values.jsonl`. It can group by `checkpoint_fingerprint`, train against `value_reward` or `empirical_continuation_value`, use the recorded model/sampling/budget definition as conditioning metadata, and evaluate without reopening raw Harbor artifacts.
