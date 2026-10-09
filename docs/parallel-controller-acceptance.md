# Bounded Parallel Controller Acceptance

## Implementation

`adaptive_rollout.controller_runtime.run_controller` now uses a bounded thread pool around the existing synchronous `run_checkpoint_continuation` primitive. `max_concurrent_rollouts` defaults to `1`; the acceptance used `2`. Each action has a distinct decision index, experiment identity, Harbor job name, branch ID, state file, run directory, checkpoint fingerprint, and pristine-regrade job.

Only the scheduler thread mutates candidate history and budget state. Workers return completed Harbor results. Fixed and Adaptive decisions therefore use completed observations plus current reservations, never rewards from unfinished work. A `CONTINUE` is exposed only after its predecessor has produced and validated a final checkpoint. A temporary lack of legal actions while work is in flight causes the scheduler to wait, not persist a premature `STOP`.

Decision files move through pending/running/completed/failed states and contain the information visible when selected. Recoverable failures reuse the same action identity and rollout state for at most `max_action_retries`; regrade-only recovery does not repeat the model rollout. Completed decision files are loaded on restart so completed experiment units are not rerun.

Alibaba sandboxes receive `are_experiment_id` metadata. Harbor remains responsible for normal environment shutdown, and the Controller additionally queries and terminates only residual sandboxes tagged for its experiment on normal Python exit or an exception handled by `atexit`.

## Budget Accounting

Before launch, each action reserves its full calls, model cost, aggregate action wall time, and configured input/output token envelope. A new action can use only:

`available = initial total - settled actual usage - in-flight reservations`

On completion, the reservation is released and actual calls, tokens, model cost, rollout time, and pristine-regrade time are settled. Provider cost limits remain soft at request boundaries, so a request can overshoot; every action records `reservation_overrun`. Failed attempts retain measured model spend and retry wall overhead. If a failed rollout consumed model budget but exact tokens cannot be recovered, its configured token reservation is charged conservatively instead of charging zero.

Shared checkpoint-prefix cost is grouped by task and source run and counted once. It is not reserved or charged again for each parallel suffix.

## Real Acceptance

Configuration: `configs/controller-parallel-acceptance-001.json`

Raw output (gitignored): `datasets/controller-parallel-acceptance-001/controller_run.json`

The run used real DeepSeek Flash calls, Alibaba Agent Sandbox through Harbor, Element and Flipt Step 3 checkpoints, and pristine patch regrade. It intentionally stopped after exactly two new two-call continuations.

| Candidate | Calls | Input / cached / output tokens | Suffix cost | Reward | Rollout + regrade wall |
|---|---:|---:|---:|---:|---:|
| Element Step 3 | 2 | 10,926 / 10,496 / 256 | `$0.000499176` | 0.0 | 265.93 s |
| Flipt Step 3 | 2 | 17,038 / 14,080 / 246 | `$0.001267080` | 0.0 | 386.71 s |

Both workers started on 2026-10-09 at `09:07:55Z`, 3 ms apart. Element completed at `09:12:21Z`; Flipt completed at `09:14:22Z`, proving approximately 265.94 seconds of execution-interval overlap. The two trajectories and normalized branch records have distinct SHA-256 hashes and distinct rollout/regrade jobs.

- Actual new model cost: `$0.001766256`.
- Shared prefixes, counted once each: `$0.002889102`.
- Budget-matched total: `$0.004655358`.
- Reserved before the second launch: 2 calls, `$0.015`, 1,200 seconds, 250,000 input tokens, and 16,384 output tokens.
- Reservation overruns: none.
- Controller wall clock: 386.72 seconds.
- Cumulative action execution time: 652.64 seconds.
- Nominal serial-time reduction: 265.92 seconds; two-slot utilization was about 84.4%.
- Infrastructure failures/retries: zero.
- Empty patches and pristine rewards: both 0.0; no extra sampling was launched.
- Active Alibaba sandboxes before and after: zero.

This is a two-trajectory infrastructure acceptance only. It does not establish stable throughput or reward improvement.

## Heterogeneous Task Readiness

`configs/controller-heterogeneous-tasks.json` is the preparation ledger and common experiment specification.

| Task | Static files / GHCR | Alibaba image | Template | Empty-patch smoke | Checkpoints |
|---|---|---|---|---|---|
| Ansible | Ready | Ready | Ready | Completed, reward 0.0 | Pending |
| NodeBB | Ready | Ready | Ready | Completed, reward 0.0 | Pending |
| OpenLibrary | Ready | Ready | Ready | Completed, reward 0.0 | Pending |
| qutebrowser | Ready | Ready | Ready | Completed, reward 0.0 | Pending |
| Vuls | Ready | Ready | Ready | Completed, reward 0.0 | Pending |

All five local task packages contain task metadata, instruction, Dockerfile, verifier runner/parser/config, solution, and tests. GitHub Actions run `37916144880` mirrored Agent-ready images under deterministic Alibaba-safe tags. `datasets/task-environment-preparation-003.json` then created each template, started a fresh Alibaba sandbox, and completed the Harbor empty-patch verifier, including NodeBB's Redis, qutebrowser's Qt/Xvfb, and Ansible's custom test environment. All expected empty patches received reward 0.0, no smoke failure was recorded, and cleanup found zero residual experiment sandboxes. No model calls were made. Step 3/7/12 checkpoints remain pending.

## Root Controller Acceptance

Configuration: `configs/root-openlibrary-acceptance-001.json`

Raw output (gitignored): `datasets/root-openlibrary-acceptance-001/controller_run.json`

One pristine OpenLibrary Root action ran through the same bounded Controller and pristine-regrade path. It stopped at the configured three-call limit with `LimitsExceeded`, used `$0.001097814`, produced an empty patch, and received pristine reward 0.0. The outcome is a valid budget-truncated agent result rather than an infrastructure failure. Cumulative rollout plus regrade wall time was 58.08 seconds, reference sandbox cost was approximately `CNY 0.00378`, and experiment cleanup reported zero residual sandboxes. This is a schema and infrastructure acceptance, not a task-performance result.

## Later Comparisons

`configs/algorithm-comparison-suite.json` fixes task partitions, model, sampling, verifier, budgets, checkpoint depths, and concurrency. Element, Flipt, NodeBB, and OpenLibrary are development tasks; Ansible, qutebrowser, and Vuls are held out for final evaluation. Adaptive estimator training is restricted to development tasks.

After image/template smoke checks and checkpoint preparation, materialize Fixed and Adaptive controller configs from the shared suite and run:

```bash
set -a; source ~/secrets.env; set +a
uv run are-run-controller --config configs/CONTROLLER_FIXED.json
uv run are-run-controller --config configs/CONTROLLER_ADAPTIVE.json
```

Root now runs through `are-run-controller`, enforces the same aggregate call/cost/token/wall stop lines, and emits `are-controller-run-v0.2`. Root pays every call from the pristine task; Fixed and Adaptive count a physically reused prefix once. The infrastructure is ready for a fair design, but no fair performance comparison should be claimed until checkpoints and matched replicated runs exist for the frozen suite.
