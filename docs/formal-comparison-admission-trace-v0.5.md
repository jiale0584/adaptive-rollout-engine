# TRACE v0.5 Formal Comparison Admission

Date: 2026-10-10

Status: `READY_FOR_FORMAL_COMPARISON=true`

The admission work completed without starting the 15-unit formal comparison.

## Gates

- Real Alibaba Root-to-Prefix canary completed with 2 Root actions, 2 restored Prefix actions, no failed actions, no fallback, and no residual sandboxes.
- All 9 held-out preparation trajectories are complete for Ansible, qutebrowser, and Vuls across seeds 20261009, 20261010, and 20261011.
- All 27 Step 3/7/12 checkpoints pass manifest hash, task identity, step, run identity, model, sampling, and preparation-budget validation.
- Checkpoint inventory SHA-256 is recorded in the materialization manifest.
- Exactly 15 immutable strategy-seed configs are materialized: 5 strategies times 3 seeds.
- The resumable suite runner validates final artifacts before skipping, refuses invalid finals, persists an atomic ledger, and enforces the global budget before each unit launch.
- Ordinary and two-stage result artifacts carry suite, unit, and unit-spec identities. Two-stage formal execution revalidates hash-pinned development evidence and the configured Root probability.
- The test suite and source compilation pass.

## Frozen Limits

- Per unit: 216 model calls, USD 0.54, and 32,400 cumulative wall seconds.
- Full suite: 3,240 model calls, USD 8.10, and 486,000 cumulative wall seconds.
- Controller concurrency: 2 rollouts.
- Formal units: 15.

## Artifacts

- Protocol: `configs/algorithm-comparison-suite-trace-v0.5.json`
- Materialization: `runs/formal-comparison-trace-v0.5/materialization_manifest.json`
- Checkpoints: `runs/formal-checkpoints-trace-v0.5/`
- Root-to-Prefix canary: `datasets/trace-two-stage-openlibrary-canary-001/controller_run.json`

## Launch Boundary

Admission and materialization do not execute formal evaluation actions. The full run starts only with an explicit invocation after credentials are loaded:

```bash
set -a
source "$HOME/secrets.env"
set +a
uv run are-comparison-suite run \
  --manifest runs/formal-comparison-trace-v0.5/materialization_manifest.json
```
