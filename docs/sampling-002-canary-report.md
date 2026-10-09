# Sampling 002 Phase B Canary Report

## Status

The formal Canary completed on 2026-10-09 with all six locked `branch-000` continuations. All six rollouts restored their designated checkpoint in a fresh Alibaba Agent Sandbox, made real DeepSeek calls, ran tools, completed Harbor verification, and received a numeric pristine regrade reward. No retry was used.

| Task | Step | Fingerprint | Branches | Successes | Task failures | Infrastructure failures | Mean reward | Distribution |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Element | 3 | `1da6730f9a38f4069816a076bdd4076c5db3d11895378b19c50cc945a3f3acec` | 1 | 0 | 1 | 0 | 0.0 | `{0.0: 1}` |
| Element | 7 | `b963be9fb1d7e9f9493d671ce283dffffcfa02fb3e7356bb7703bb0bdcf03173` | 1 | 0 | 1 | 0 | 0.0 | `{0.0: 1}` |
| Element | 12 | `ef191bb83b7eb13852fa1e52afe9f458f689731164d5b142a4e5b7f37dc20b65` | 1 | 0 | 1 | 0 | 0.0 | `{0.0: 1}` |
| Flipt | 3 | `8ccb75e842f1a6d0491a540f8990bd69ecd783e20193fba36fdc422c3b90594a` | 1 | 0 | 1 | 0 | 0.0 | `{0.0: 1}` |
| Flipt | 7 | `6b66cfb1f2d3279f50af238580a35c701e21cdefccb146bac59f8ab56be97116` | 1 | 0 | 1 | 0 | 0.0 | `{0.0: 1}` |
| Flipt | 12 | `06075fcdbcb74c9aa39195b194a4b4d314fe1b7527dceda332ea1cfbd59eac81` | 1 | 0 | 1 | 0 | 0.0 | `{0.0: 1}` |

Every outcome was a valid `budget_truncated_task_failure` with an empty patch and pristine reward `0.0`. Element steps 3 and 12 crossed the `$0.02` pre-request soft limit on their final request; the other four reached their applicable call or cost stopping condition without an accounting error. These outcomes are not infrastructure failures.

## Usage And Timing

All token and model-cost values are measured. Times are measured host wall times unless identified as an in-Agent span.

| Task | Step | Calls | Input | Cached | Output | Suffix cost | Restore | Rollout wall | Regrade wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Element | 3 | 15 | 318,985 | 291,456 | 9,122 | `$0.020953836` | 1.34 s | 186.94 s | 133.53 s |
| Element | 7 | 15 | 324,929 | 302,208 | 3,704 | `$0.013074348` | 1.26 s | 166.33 s | 127.26 s |
| Element | 12 | 12 | 374,783 | 357,632 | 12,589 | `$0.022397892` | 1.57 s | 202.71 s | 142.27 s |
| Flipt | 3 | 15 | 253,102 | 236,928 | 5,261 | `$0.012586968` | 0.55 s | 50.34 s | 6.37 s |
| Flipt | 7 | 15 | 317,961 | 298,880 | 4,814 | `$0.013294380` | 0.57 s | 50.98 s | 6.05 s |
| Flipt | 12 | 15 | 434,173 | 415,616 | 6,278 | `$0.015594396` | 0.67 s | 57.79 s | 6.62 s |
| **Total** | | **87** | **2,023,933** | **1,902,720** | **41,768** | **`$0.097901820`** | **5.95 s** | **715.08 s** | **422.10 s** |

The six rollout/regrade pairs spent 22.50 seconds in measured sandbox environment setup. The continuation Agents spent 227.09 seconds total, including 222.91 model seconds and 1.88 tool seconds. Sequential Canary elapsed time was 1,135.20 seconds, below the 7,200-second gate.

| Task | Step | Rollout sandbox setup | Regrade sandbox setup | Rollout verifier | Pristine verifier |
|---|---:|---:|---:|---:|---:|
| Element | 3 | 2.41 s | 1.86 s | 119.28 s | 128.92 s |
| Element | 7 | 1.76 s | 1.31 s | 122.36 s | 123.12 s |
| Element | 12 | 1.81 s | 2.44 s | 123.58 s | 130.27 s |
| Flipt | 3 | 2.05 s | 1.83 s | 1.18 s | 2.00 s |
| Flipt | 7 | 1.90 s | 1.36 s | 1.29 s | 1.95 s |
| Flipt | 12 | 1.94 s | 1.84 s | 1.26 s | 1.84 s |

Using Alibaba's published Default QoS reference rate of `CNY 0.234/hour` for 1 vCPU and 4 GiB, the 1,137.18 seconds of summed rollout and regrade wall time imply approximately `CNY 0.074`. This is an estimate, not a provider bill. Template-build, ACR, network, verifier, and any pricing dimensions outside that reference rate remain unavailable locally.

## Cost Accounting

The measured suffix cost is `$0.097901820`, below the Canary stop gate of `$0.15`. The two shared root prefixes cost `$0.011401278`: Element `$0.004237782` and Flipt `$0.007163496`. Shallower checkpoints are nested states from those roots, so their cumulative prefix costs must not be added again.

| Task | Step | Cumulative prefix | Independent suffix | Per-cell measured total |
|---|---:|---:|---:|---:|
| Element | 3 | `$0.000987966` | `$0.020953836` | `$0.021941802` |
| Element | 7 | `$0.002050158` | `$0.013074348` | `$0.015124506` |
| Element | 12 | `$0.004237782` | `$0.022397892` | `$0.026635674` |
| Flipt | 3 | `$0.001901136` | `$0.012586968` | `$0.014488104` |
| Flipt | 7 | `$0.004132488` | `$0.013294380` | `$0.017426868` |
| Flipt | 12 | `$0.007163496` | `$0.015594396` | `$0.022757892` |

The deduplicated measured model cost for Phase A roots plus Phase B Canary suffixes is therefore `$0.109303098`. A naive sum of all six per-checkpoint prefix costs would be `$0.020473026` and would incorrectly charge shared prefix work more than once. Restore has measured wall time but no separately metered model cost or locally available cloud charge.

## Artifact Locations

- Dataset manifest: `datasets/prefix-values-sampling-002/dataset_manifest.json`
- Continuation records: `datasets/prefix-values-sampling-002/continuations.jsonl`
- Checkpoint aggregates: `datasets/prefix-values-sampling-002/checkpoint_values.jsonl`
- Per-branch state: `datasets/prefix-values-sampling-002/records/<task>/<checkpoint>/branch-000.json`
- Captured ATIF trajectories and patches: `datasets/prefix-values-sampling-002/runs/<checkpoint-run>/branches/branch-000/`
- Checkpoints: `runs/prefix-values-sampling-002/checkpoints/<task>/<step>/`
- Raw Harbor rollout and regrade jobs: `~/Projects/SWE-bench_Pro-os/jobs/prefix-values-sampling-002-*-step-*-branch-000*/`

Raw trajectories and local experiment data remain ignored by Git under the repository's existing artifact policy. This report is the tracked experiment summary.

| Task | Step | Dataset run | Harbor rollout job; pristine regrade appends `-regrade` |
|---|---:|---|---|
| Element | 3 | `datasets/prefix-values-sampling-002/runs/prefix-values-sampling-002-d99b487200-step-0003/branches/branch-000/` | `prefix-values-sampling-002-d99b487200-step-0003-branch-000` |
| Element | 7 | `datasets/prefix-values-sampling-002/runs/prefix-values-sampling-002-d99b487200-step-0007/branches/branch-000/` | `prefix-values-sampling-002-d99b487200-step-0007-branch-000` |
| Element | 12 | `datasets/prefix-values-sampling-002/runs/prefix-values-sampling-002-d99b487200-step-0012/branches/branch-000/` | `prefix-values-sampling-002-d99b487200-step-0012-branch-000` |
| Flipt | 3 | `datasets/prefix-values-sampling-002/runs/prefix-values-sampling-002-40e5b41942-step-0003/branches/branch-000/` | `prefix-values-sampling-002-40e5b41942-step-0003-branch-000` |
| Flipt | 7 | `datasets/prefix-values-sampling-002/runs/prefix-values-sampling-002-40e5b41942-step-0007/branches/branch-000/` | `prefix-values-sampling-002-40e5b41942-step-0007-branch-000` |
| Flipt | 12 | `datasets/prefix-values-sampling-002/runs/prefix-values-sampling-002-40e5b41942-step-0012/branches/branch-000/` | `prefix-values-sampling-002-40e5b41942-step-0012-branch-000` |

## Integrity And Independence

The collector recorded six distinct experiment identities, six checkpoint fingerprints, six rollout jobs, and six pristine regrade jobs. The six raw trajectory files have distinct SHA-256 hashes. Each rollout used a fresh sandbox, restored the expected repository base and Agent state, and reported its own restore timing. No infrastructure attempt, retry, duplicate rollout, checkpoint drift, patch mismatch, or reward mismatch was observed. Alibaba listed zero active sandboxes after collection.

All six patches happen to have the empty-file SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`; this common result does not imply shared mutable state. The unique jobs, fingerprints, experiment identities, and trajectory hashes provide the relevant isolation evidence.

## Prefix Value Signal

The Canary observed no nonzero reward. Every checkpoint has empirical value `0.0`, success proportion `0/1`, and distribution `{0.0: 1}`. There is therefore no observed reward separation by task or depth. Because the formal Canary contains only one continuation per checkpoint, it also cannot estimate within-checkpoint stochastic variance or determine whether repeated continuations from the same state diverge. The earlier two-branch Element step-7 infrastructure acceptance also produced two zeros, but it is supporting integration evidence rather than an additional locked Sampling 002 label.

These data establish that checkpoint restore, independent continuation, accounting, and pristine regrade work end to end. They do not support fitting, validating, ranking, or calibrating a counterfactual prefix value estimator: the target has zero variance, there are only six labels, and there is no within-cell replication in the Canary.

The minimum protocol-preserving next step is the already frozen Phase B Expansion, which adds branches 001-003 for every checkpoint and can reveal within-checkpoint variation. No budget, task, depth, or reward definition should be changed merely to seek a positive label. If the locked 24-label expansion remains all zero, a separately versioned experiment would need broader task selection or a justified continuation-policy change before estimator claims are possible.

## Expansion Gate

The formal technical gate is satisfied: 6/6 numeric regrades, zero final or historical infrastructure failures, complete timing and model accounting, suffix cost `$0.097901820 < $0.15`, sequential time below two hours, no identity drift, and a strict expansion dry-run reporting `ready_for_collection=true`. Expansion still requires separate explicit approval and was not started. Passing this gate does not mean the current all-zero Canary is sufficient for Prefix Value Estimation.
