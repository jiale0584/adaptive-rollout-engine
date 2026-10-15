# Evidence

This directory contains two different evidence classes.

## Final Three-Strategy Experiment

`agentic-rl-three-strategy-v1/` is the compact public bundle for the project's primary final result. It contains a machine-readable summary, SVG figure, checksum list, and a local raw-archive index. The authoritative public interpretation is `docs/formal-three-strategy-results.md`.

The large raw archive remains under ignored `runs/agentic-rl-three-strategy-v1/`. It is intentionally not mirrored into Git because it contains trajectories, patches, Sandbox artifacts, and logs. The public index records stable paths and SHA-256 values for the authoritative local report, analysis, manifest, ledger, and summary.

## Frozen Estimator Inputs

`multitask-prefix-values-002/continuations.jsonl` and `prefix-values-sampling-004-budget-20/continuations.jsonl` are minimized, immutable inputs to `SmoothedEmpiricalBudgetEstimator`. They contain only completed continuation fields used by the frozen allocation policy. Raw trajectories, patches, verifier logs, and local artifact paths remain excluded from Git.

Their SHA-256 hashes and four-task development allowlist are frozen in the formal protocols. Formal runs reject a missing allowlist, missing hash, hash mismatch, duplicate observation, unsupported schema, non-binary reward, or evidence task outside that allowlist. These 12 rows contain 5 successes and 7 failures; they are estimator inputs, not r3 result evidence.

## Generated Formal Results

`expanded-comparison-trace-v0.7.1-r3/` is generated from the local admitted and failed controller artifacts under `datasets/expanded-comparison-trace-v0.7.1-r3/`. It contains compact strategy, seed, task-stability, paired-comparison, shared-prefix, audit, summary, and SVG chart outputs. The authoritative interpretation is `docs/formal-comparison-trace-v0.7.1-r3-results.md`.

Regenerate and validate it with:

```bash
uv run python scripts/analyze_expanded_comparison.py \
  --dataset-root datasets/expanded-comparison-trace-v0.7.1-r3 \
  --output-dir evidence/expanded-comparison-trace-v0.7.1-r3 \
  --bootstrap-repetitions 50000
```

The command requires the local raw dataset, re-runs strict completion validation, verifies frozen identities, validates estimator evidence with the production loader and declared hashes, cross-checks TRACE factual lineage against root observations, recomputes reward groups and pairs, and refuses totals that differ from the audited r3 constants. Generated paths are repository-relative where possible. The primary task-cluster analysis is accompanied by a repository-cluster sensitivity; exact sign-flip and Holm results are explicitly post-hoc. `formal-comparison-trace-v0.6-summary.json` remains separate historical evidence and must not be pooled with r3.
