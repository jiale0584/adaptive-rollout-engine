# TRACE v0.6 Revised Continuation Admission

Date: 2026-10-10

Status: `RECOVERED_FOR_CONTINUATION`

TRACE v0.6 is a post-hoc protocol revision after the frozen v0.5 run stopped. It is not the original v0.5 experiment and must not be reported as such. The task set, seeds, model, sampling, verifier, action budgets, estimator, controller settings, and TRACE algorithm parameters are unchanged.

## Budget Clarification

- The per-Action USD values, USD 0.025 for checkpoint Actions and USD 0.03 for Root Actions, remain soft stop targets.
- A final provider request may cross its Action USD target. The tail is recorded and fully charged.
- Calls, input tokens, output tokens, and wall time retain their existing Action constraints; an overrun in any of those dimensions is invalid.
- Hard Unit limits remain 216 Calls, USD 0.54, 32,400 seconds, 21,000,000 input tokens, and 2,100,000 output tokens.
- Hard Global limits remain 3,240 Calls, USD 8.10, 486,000 seconds, 315,000,000 input tokens, and 31,500,000 output tokens.
- Hard-budget admission is reconstructed from charged shared-prefix usage, completed Action increments, and settled failed attempts. It does not rely on potentially zero-clamped `remaining_budget`.

## Historical Audit

Five v0.5 results were re-hashed and validated against their original manifest, configs, Suite Hash, unit identities, tasks, model, sampling, verifier execution records, and Action layout. Their reconstructed charged totals are:

| Measure | Actual | Five-Unit Hard Envelope |
|---|---:|---:|
| Model Calls | 1,078 | 1,080 |
| Model USD | 0.807653670 | 2.70 |
| Accounted wall seconds | 19,865.993226 | 162,000 |
| Input tokens | 18,313,360 | 105,000,000 |
| Output tokens | 709,182 | 10,500,000 |

Shared checkpoint prefixes are deduplicated by source trajectory and charged once per Fixed unit. Their usage is included in every total above. The only Action overrun is `fixed_branching-seed-20261010`, decision 14: USD 0.000302486 above its USD 0.025 soft target. Its complete Unit cost is USD 0.226926534, including USD 0.024284460 of charged shared-prefix cost, below the USD 0.54 hard limit.

## Carry-Over Evidence

- Source v0.5 Suite SHA-256: `d70cca721ed3562c999e3555cefd9dd3167f1274f608103cf01117379e83d393`
- Source manifest SHA-256: `b37029946d1d531d70923737c51be28adb5937eabb9d97a9e65d0242a1e67013`
- Revised v0.6 Suite SHA-256: `7309f6fe23da6c11d133bf6f677198cb5df12088d4ffe7361913a4c5956c26e0`
- Reused results: 5
- Pending results: 10

The v0.6 ledger references the original v0.5 result files. It records each source result hash, source config hash, source unit-spec hash, source manifest hash, and a compatibility-spec hash. No v0.5 result or identity field is copied or rewritten.

## Recovery State

- Protocol: `configs/algorithm-comparison-suite-trace-v0.6.json`
- Materialization: `runs/formal-comparison-trace-v0.6/materialization_manifest.json`
- Independent ledger: `runs/formal-comparison-trace-v0.6/execution_ledger.json`
- Ledger state: 5 `carried`, 10 `pending`

The remaining ten units may be resumed with the existing Harbor, Alibaba Cloud Sandbox, and DeepSeek stack after loading credentials from `~/secrets.env`. The runner rechecks carry-over hashes and all five Global hard-budget dimensions before launching new work.
