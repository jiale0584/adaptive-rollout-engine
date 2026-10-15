# Three-Strategy Experiment Archive Index

## Public Bundle

- `docs/formal-three-strategy-results.md`: concise authoritative public interpretation.
- `evidence/agentic-rl-three-strategy-v1/summary.json`: machine-readable totals, task/seed breakdowns, resources, configuration, hashes, version boundary, and limitations.
- `evidence/agentic-rl-three-strategy-v1/strategy-results.svg`: portfolio figure.
- `evidence/agentic-rl-three-strategy-v1/SHA256SUMS`: checksums for public evidence and authoritative local inputs.

## Local Raw Archive

Raw artifacts remain in the ignored repository-relative directory:

```text
runs/agentic-rl-three-strategy-v1/
```

The archive is approximately 118 MB and contains:

- `FINAL_REPORT.md`: authoritative human report.
- `final-analysis.json`: authoritative final machine analysis.
- `checkpoints/`: 27 stateful checkpoints plus nine preparation records, approximately 4.2 MB.
- `suite/materialization_manifest.json`: checkpoint inventory, unit configs, and frozen identities.
- `suite/execution_ledger.json`: durable unit and budget ledger.
- `suite/summary.json`: final controller-unit usage summary.
- `suite/configs/`: nine materialized strategy-seed configs.
- `suite/results/`: nine complete controller result trees, approximately 34 MB together with suite metadata.
- `evidence/`: archived excluded startup incidents, approximately 79 MB.
- orchestrator and resume logs used for local incident review.

`runs/` is excluded by `.gitignore`. Do not add raw trajectories, patches, Sandbox artifacts, logs, credentials, or environment files to Git. This index and its checksums are the lookup bridge between the public bundle and local source evidence.

## Authoritative Local Checksums

| File | SHA-256 |
|---|---|
| `runs/agentic-rl-three-strategy-v1/FINAL_REPORT.md` | `0a907c80b20f8c953bbcba82faeb5ff42017f343d73ef313374cf16a0ea1fd5d` |
| `runs/agentic-rl-three-strategy-v1/final-analysis.json` | `ba13b757fa2b5ec7940da9adbcc524ddc2493460aa61189cdfd91e9cfea15a5a` |
| `runs/agentic-rl-three-strategy-v1/suite/materialization_manifest.json` | `18d9e1d61c979abfa7fb6de00a33a59d88583a32913354287b3e594b38d32e27` |
| `runs/agentic-rl-three-strategy-v1/suite/execution_ledger.json` | `638ca5f6cbe3d4a4dca23b5930a549e49b9e23510f7e9004be9389844cbcfc02` |
| `runs/agentic-rl-three-strategy-v1/suite/summary.json` | `e943fc75788a03f0c349bd8b2d45261961d86fbf9b18a145340c379a3acdffec` |

## Frozen Configuration And Estimator Inputs

| File | SHA-256 |
|---|---|
| `configs/agentic-rl-three-strategy-v1.json` | `3c51fe1b45c53e1c73e2dfcf1f8e13e725b703dce27b35e26da7a902e72a8c85` |
| `evidence/posthoc-prefix-estimator-v1/runtime_model.json` | `08b4a54cb0e7eaa27c8ec460120780760dc34df998cd69c7ca0b315851c21375` |
| `evidence/posthoc-prefix-estimator-v1/runtime_model_training_tasks.csv` | `53451536a3750a5984438ebb5ad2a3eb469e66155f462233ba0b57921a3bcf09` |
| `evidence/prefix-values-sampling-004-budget-20/continuations.jsonl` | `5431414c95acae1ffb7d977f7de60fc0ee96680b92a27dc8cf3a51f36866bd28` |
| `evidence/multitask-prefix-values-002/continuations.jsonl` | `900f51e9ff98bd63cff4b4a0bd78b3a0e64db4d9b3b5ec23e0720ed7e45d1374` |

Frozen experiment identities:

- Protocol: `3c51fe1b45c53e1c73e2dfcf1f8e13e725b703dce27b35e26da7a902e72a8c85`
- Estimator: `08b4a54cb0e7eaa27c8ec460120780760dc34df998cd69c7ca0b315851c21375`
- Checkpoint inventory: `396843791b058d1f1ea886966bc8e3c1d5a9040e2a7cc9b11d434a7569fd9beb`
- Suite: `aabfdc7f977a88e3dd706fe9bf73ab34f16b24ee1034d9c013621b0d0d9a6aa4`

## Code Version Mapping

- Formal experiment: pre-`7bcf44a` Adaptive scheduling behavior.
- Exact formal runtime Git SHA: not embedded in the formal artifacts; no commit is inferred.
- Final online scheduling fix: `7bcf44a0d069c13086bfd3e3b0deb8c035435231`.
- Fix behavior: at most one in-flight Adaptive branch per checkpoint, concurrency retained across checkpoints, verified reward visible before rebranching, and online `sample_count` used in scoring.
- Fix evidence: committed local integration regression in `tests/test_controller_runtime.py`.
- Post-fix real large-scale comparison: not run.

The release Tag identifies the final archived repository state, not the exact pre-fix runtime that produced the 162 formal actions.
