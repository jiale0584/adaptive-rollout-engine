# TRACE v0.5 Formal Comparison: Stopped Run Report

Status: `stopped_on_data_integrity_error`

## Executive Result

The frozen comparison stopped automatically on a data-integrity gate. The run did not complete, so it cannot support a five-strategy superiority claim. No TRACE-style or Cost-aware unit was started, and no result below is presented as RL training-performance improvement.

- Suite SHA-256: `d70cca721ed3562c999e3555cefd9dd3167f1274f608103cf01117379e83d393`
- Checkpoint inventory SHA-256: `f82a9b06e8a00c62366b104b2175b9f22bc98c9672b89d0c14e8337b333219ee`
- Formal admission commit: `12eff80965b236c2622f0ecfebd1924c7e67a789`
- Valid completed units: 4/15 (12/45 task-level units)
- Executed but invalid units: 1 (3 task-level units)
- Not started: 10 units (30 task-level units)

## Stop Event

`fixed_branching-seed-20261010` completed 18 actions, but qutebrowser checkpoint Step 12 exceeded its USD 0.025 action reservation by USD 0.000302486. The validator rejected the unit before the next unit launched. Re-running the whole unit would consume another frozen unit allocation, so execution remained stopped rather than silently expanding or reallocating the budget.

## Attempted Cost

- Accounted model calls: 1078/3,240
- Actual model API cost, including charged shared prefixes: USD 0.807654/8.10
- Input tokens: 18,313,360
- Output tokens: 709,182
- Sandbox/action metered-seconds proxy: 19,865.99
- Sandbox estimate: CNY 1.291290
- Verifier time: 6,855.21 seconds
- End-to-end elapsed wall-clock: 10,306.40 seconds
- Sum of unit wall-clock: 10,279.30 seconds
- Parallel efficiency proxy (cumulative action time / elapsed): 1.839
- Image build, template build, and other cloud costs are unavailable; sandbox cost is a reference-rate estimate rather than an invoice. USD and CNY are not combined into one scalar.

## Unit Inventory

| Strategy | Seed | Status | Reward | Pairs | Model USD | Sandbox CNY |
|---|---:|---|---:|---:|---:|---:|
| Root Uniform Sampling | 20261009 | completed_valid | 0 | 0 | 0.145195 | 0.238977 |
| Root Uniform Sampling | 20261010 | completed_valid | 0 | 0 | 0.139440 | 0.237114 |
| Root Uniform Sampling | 20261011 | completed_valid | 0 | 0 | 0.130450 | 0.235845 |
| Fixed Branching | 20261009 | completed_valid | 0 | 0 | 0.165642 | 0.275925 |
| Fixed Branching | 20261010 | executed_invalid | 1 | 1 | 0.226927 | 0.303430 |
| Fixed Branching | 20261011 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| Success-oriented Adaptive | 20261009 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| Success-oriented Adaptive | 20261010 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| Success-oriented Adaptive | 20261011 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| TRACE-style Contrastive | 20261009 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| TRACE-style Contrastive | 20261010 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| TRACE-style Contrastive | 20261011 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| Cost-aware Contrastive | 20261009 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| Cost-aware Contrastive | 20261010 | not_started | 0 | 0 | 0.000000 | 0.000000 |
| Cost-aware Contrastive | 20261011 | not_started | 0 | 0 | 0.000000 | 0.000000 |

## Valid Metrics

Only the four validator-accepted units are included here. The invalid Fixed Branching seed is retained in the machine-readable appendix but excluded from aggregate inference.

| Strategy | Valid Seeds | Reward | Informative Root | Informative Prefix | Mixed Groups | Success-Failure Pairs | Model USD | Sandbox CNY |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Root Uniform Sampling | 3/3 | 0 | 0 | 0 | 0 | 0 | 0.415085 | 0.711935 |
| Fixed Branching | 1/3 | 0 | 0 | 0 | 0 | 0 | 0.165642 | 0.275925 |
| Success-oriented Adaptive | 0/3 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0.000000 |
| TRACE-style Contrastive | 0/3 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0.000000 |
| Cost-aware Contrastive | 0/3 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0.000000 |

| Strategy | Reward/USD | Pairs/USD | Best-of-Budget Task Success | Model Calls | Input Tokens | Output Tokens | Verifier s | Unit Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Root Uniform Sampling | 0.000 | 0.000 | 0.000 | 646 | 8373229 | 335603 | 4123.63 | 5958.28 |
| Fixed Branching | 0.000 | 0.000 | 0.000 | 216 | 4477019 | 159928 | 1372.72 | 2076.88 |
| Success-oriented Adaptive | NA | NA | NA | 0 | 0 | 0 | 0.00 | 0.00 |
| TRACE-style Contrastive | NA | NA | NA | 0 | 0 | 0 | 0.00 | 0.00 |
| Cost-aware Contrastive | NA | NA | NA | 0 | 0 | 0 | 0.00 | 0.00 |

The three valid Root Uniform seeds produced no positive rewards, informative root groups, mixed groups, or success-failure pairs. The one valid Fixed Branching seed also produced no positive rewards or pairs. The invalid Fixed Branching seed observed one Ansible success and one root-local/checkpoint-local success-failure pair, but those observations are not admitted to the valid comparison because the same unit violated its action reservation.

## Per-Task Observations

| Unit | Task | Actions | Reward | Calls | Input Tokens | Output Tokens | Model USD | Verifier s | Overruns |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| root_uniform-seed-20261009 | Ansible | 6 | 0 | 72 | 771519 | 40068 | 0.043953 | 212.77 | 0 |
| root_uniform-seed-20261009 | Vuls | 6 | 0 | 72 | 938540 | 13595 | 0.028064 | 1064.20 | 0 |
| root_uniform-seed-20261009 | qutebrowser | 6 | 0 | 72 | 1200118 | 58636 | 0.073178 | 100.04 | 0 |
| root_uniform-seed-20261010 | Ansible | 6 | 0 | 72 | 708871 | 40169 | 0.048069 | 208.31 | 0 |
| root_uniform-seed-20261010 | Vuls | 6 | 0 | 72 | 861803 | 11897 | 0.024115 | 1074.43 | 0 |
| root_uniform-seed-20261010 | qutebrowser | 6 | 0 | 72 | 1202025 | 66361 | 0.067256 | 92.95 | 0 |
| root_uniform-seed-20261011 | Ansible | 6 | 0 | 70 | 634047 | 24780 | 0.043993 | 209.02 | 0 |
| root_uniform-seed-20261011 | Vuls | 6 | 0 | 72 | 942617 | 15307 | 0.028085 | 1067.64 | 0 |
| root_uniform-seed-20261011 | qutebrowser | 6 | 0 | 72 | 1113689 | 64790 | 0.058372 | 94.27 | 0 |
| fixed_branching-seed-20261009 | Ansible | 6 | 0 | 60 | 1234692 | 31058 | 0.031145 | 210.11 | 0 |
| fixed_branching-seed-20261009 | Vuls | 6 | 0 | 60 | 1050126 | 17122 | 0.020331 | 1067.67 | 0 |
| fixed_branching-seed-20261009 | qutebrowser | 6 | 0 | 60 | 1762663 | 92249 | 0.093411 | 94.94 | 0 |
| fixed_branching-seed-20261010 | Ansible | 6 | 1 | 60 | 1009450 | 44674 | 0.061588 | 206.14 | 0 |
| fixed_branching-seed-20261010 | Vuls | 6 | 0 | 60 | 1872977 | 48189 | 0.046568 | 1058.09 | 0 |
| fixed_branching-seed-20261010 | qutebrowser | 6 | 0 | 60 | 2043291 | 97376 | 0.094487 | 94.63 | 1 |

Shared prefix creation is charged at unit level and is therefore included in unit/global model and sandbox totals, not arbitrarily allocated among task rows.

## Statistical Interpretation

No paired five-strategy estimate or confidence interval is reported. Three evaluation tasks are the independent task clusters; the 45 planned task-level units are repeated strategy/seed measurements, not 45 independent tasks. With three strategies entirely unobserved and Fixed Branching incomplete, bootstrap or significance calculations would be misleading.

## Trees, Decisions, Failures, and Recovery

Each attempted unit's `controller_run.json` contains its complete `trajectory_tree`, ordered decisions, root/prefix locality identifiers, factual reward provenance, action timing, and immutable branch-record paths. `analysis.json` carries those trees plus compact task summaries. There were no infrastructure failures and no action retries in the attempted units. Cleanup rechecked all five started experiment IDs and found zero live Sandbox instances.

## Conclusion

This stopped run does not support or refute TRACE-style or Cost-aware superiority because neither strategy was reached. It also does not provide a complete Root-versus-Fixed comparison. The valid negative Root and Fixed results are preserved. Before a new formally admitted batch, use a protocol-approved action cost ceiling that safely covers provider soft-limit overshoot or make hard provider-side cost termination enforceable; do not reinterpret this run as complete or merge a replacement unit into this suite.

## Artifacts

- Machine-readable stopped-run analysis: `runs/formal-comparison-trace-v0.5/analysis.json`
- Atomic execution ledger: `runs/formal-comparison-trace-v0.5/execution_ledger.json`
- Raw immutable results: `runs/formal-comparison-trace-v0.5/results/`
- Materialization manifest: `runs/formal-comparison-trace-v0.5/materialization_manifest.json`
