# Prefix Value Sampling 002 Plan

This design is frozen before any Sampling 002 prefix or continuation outcome is observed. It does not authorize a paid run.

## Metadata Inventory

The local SWE-bench Pro V2 inventory contains 642 valid schema 1.4 task manifests across 11 repositories. All 642 are labeled `difficulty=medium` and `category=debugging`. The available metadata therefore cannot support difficulty or category stratification. Sampling 002 will not claim such coverage or substitute tasks after observing success or failure. Obtaining other strata requires a separately versioned task source and a new pre-outcome plan.

## Locked Selection

1. Freeze the current 642-manifest inventory.
2. Exclude `ansible/ansible`, which Pilot 001 already represents.
3. Sort repositories case-insensitively and select the first two.
4. Within each repository, select the lexicographically first task ID.
5. For each selected task, use depths 3, 7, and 12 from one nested prefix trajectory.
6. Never replace a task or depth based on prefix termination, continuation reward, verifier result, or estimator output.

| Repository | Locked task ID | Depths |
|---|---|---|
| `element-hq/element-web` | `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | 3, 7, 12 |
| `flipt-io/flipt` | `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | 3, 7, 12 |

This is a complete 2-task by 3-depth crossed design. It removes the previous perfect task-depth confounding and retains minimal cross-task coverage. The two tasks are still a deterministic convenience sample, so they do not establish broad task generalization.

## Recorder Decision

No checkpoint format or restore change is required. `CheckpointAgent` already supports periodic snapshots and an independent stop step. Sampling preparation only exposes the existing `checkpoint_every` option through the Harbor adapter. One root rollout per task saves every step, stops at step 12, and exports steps 3, 7, and 12. This avoids six independent prefix executions and keeps all depths for a task nested in the same stochastic trajectory.

If an agent terminates naturally before step 12, Phase A fails for that locked task. Do not replace it or generate separate depth-specific trajectories.

## Fixed Continuation Policy

Both phases retain Pilot 001 settings:

- Model: DeepSeek Flash.
- Temperature: `0.7`, applied to prefix and continuation requests.
- Remaining continuation budget: 15 calls, `$0.02` pre-request soft model-cost limit, and 1800 seconds.
- Pristine replay/regrade for every rollout with complete artifacts.
- At most two attempts per branch; regrade failures reuse rollout-complete state.
- LLM critic disabled.

The target remains `P(pristine_regrade_reward == 1.0 | checkpoint, model, temperature=0.7, remaining budget)`. Infrastructure failures are excluded, not assigned reward zero. Natural success, budget-truncated patch success, genuine task failure, and infrastructure failure remain separate outcomes.

## Phase A: Checkpoint Preparation

Preflight, with no model API or sandbox work:

```bash
uv run are-run \
  --task instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan \
  --job-name prefix-values-sampling-002-element \
  --out runs/prefix-values-sampling-002 \
  --prepare-checkpoint-steps 3,7,12 \
  --sampling-config '{"temperature":0.7}' \
  --dry-run

uv run are-run \
  --task instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1 \
  --job-name prefix-values-sampling-002-flipt \
  --out runs/prefix-values-sampling-002 \
  --prepare-checkpoint-steps 3,7,12 \
  --sampling-config '{"temperature":0.7}' \
  --dry-run
```

After explicit approval, remove only `--dry-run` and select the configured sandbox provider. Each command runs one paid root prefix and performs no continuation or regrade.

Phase A acceptance requires all six checkpoint directories to pass manifest hash validation, task identity validation, and exact step validation. Each task's three manifests must share its source run ID and represent steps 3, 7, and 12. Record observed calls, prefix cost, and wall time before Phase B.

Phase A stop conditions:

- Stop immediately on natural termination before step 12, missing/corrupt checkpoint files, task/step mismatch, or a second infrastructure failure.
- A single infrastructure failure may receive one manual retry with a new `--job-name` ending in `-attempt-002`; it must write the same checkpoint paths. No other Phase A retry is allowed.
- Do not replace the task or synthesize the missing depth.
- Stop for renewed approval if combined observed prefix model cost exceeds `$0.05` or sequential wall time exceeds 60 minutes.

## Phase B1: Continuation Canary

`configs/sampling-002-canary.json` requests one continuation from each of six cells. Before Phase A, only structural validation is possible:

```bash
uv run are-collect-prefix-values \
  --config configs/sampling-002-canary.json \
  --dry-run \
  --allow-missing-checkpoints
```

After Phase A, rerun without `--allow-missing-checkpoints`; this strict dry-run must report six fingerprints and `ready_for_collection=true`. Only then, and only after explicit paid-run approval, run the canary without `--dry-run`.

Canary acceptance requires all six records to complete with numeric pristine rewards. Genuine reward-zero task outcomes are valid and do not fail the gate. Every record must have the expected fingerprint, patch hash, rollout/regrade wall time, restore/agent/model/tool timing, and budget accounting. Any recoverable failure may be retried once by rerunning the same command; regrade retry must preserve the rollout job and patch hash. Stop before expansion on any unrecoverable artifact failure, exhausted retry, unexplained duplicate rollout, missing timing/accounting, or aggregate observed suffix model cost above `$0.15`.

## Phase B2: Locked Expansion

`configs/sampling-002-expand.json` uses the same experiment ID, output directory, identities, policy, and retry cap, but raises each cell from one to four continuations. The collector skips completed `branch-000` canaries and creates only branches 001-003.

Run a strict dry-run after canary acceptance:

```bash
uv run are-collect-prefix-values \
  --config configs/sampling-002-expand.json \
  --dry-run
```

Expansion requires separate explicit approval. Stop expansion on an unrecoverable artifact failure, any branch exhausting two attempts, policy/fingerprint drift, aggregate Sampling 002 suffix model cost above `$0.60`, or total sequential Phase B elapsed time above six hours. A valid negative reward is not a stop condition and must not trigger task replacement.

## Cost, Jobs, And Time

All dollar limits below are model API amounts. Sandbox and verifier monetary pricing is unavailable locally and must be checked in the provider dashboard before each paid phase. The `$0.02` continuation limit is checked before a request, so final-request overshoot prevents a hard dollar ceiling.

| Stage | New outcomes | Model calls without retries | Configured suffix limit | Modal jobs without retries | Modal jobs with one retry each | Sequential planning time |
|---|---:|---:|---:|---:|---:|---:|
| Phase A | 6 checkpoints | at most 24 prefix calls | none; stop gate `$0.05` observed | 2 | at most 4 | 10-40 min expected; stop at 60 min |
| Phase B1 canary | 6 | at most 90 | `$0.12` plus overshoot | 12 | at most 18 | 36-84 min expected; stop at 2 hr |
| Phase B2 expansion | 18 | at most 270 | `$0.36` plus overshoot | 36 | at most 54 | 108-252 min expected; cumulative stop at 6 hr |
| Total | 24 outcomes + 6 checkpoints | at most 384 | `$0.48` suffix plus prefix and overshoot | 50 | at most 76 | approximately 2.5-6 hr expected |

Retry request envelopes are at most 180 calls for canary and 540 for expansion if every first continuation attempt consumes all 15 calls. Pilot 001's valid suffixes averaged about `$0.0151`; that suggests roughly `$0.09` for canary and `$0.27` for expansion before retries, but this is only a planning estimate, not a cap. Prefix cost is unknown because context length grows with depth; Pilot 001's step-5 prefix costs imply an order-of-magnitude estimate around `$0.01-$0.03` for two step-12 prefixes.

Time estimates use Pilot 001's observed complete rollout-plus-regrade spans of roughly 6-14 minutes per continuation and include broad cold-start variation. Configured task/build/verifier timeouts can produce longer runs; provider stalls and Modal charges remain unknown.

## Interpretation

Pilot 001's six valid labels were all successful, budget-truncated samples from one task at one depth. They remain pipeline evidence only and are not estimator generalization evidence. Sampling 002 does not manufacture failures, alter budgets to seek negative labels, or replace successful tasks. With only two task groups, any estimator result remains exploratory even though within-task depth comparisons become possible.
