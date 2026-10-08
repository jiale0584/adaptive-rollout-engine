# Prefix Value Pilot 001

This was a deliberately small, exploratory real-environment run. Raw trajectories, dataset JSONL, local paths, and sandbox artifacts remain excluded from Git.

## Configuration

- One SWE-bench Pro V2 task
- Three distinct checkpoint fingerprints, all at API call 5
- Four requested continuations per checkpoint, 12 total
- DeepSeek Flash with temperature `0.7`
- Per continuation: 15 additional API calls, `$0.02` pre-request soft cost limit, and 1800 seconds
- Separate pristine regrade for each continuation that reached grading

## Outcomes

- Requested continuations: 12
- Valid continuation outcomes: 6
- Infrastructure failures: 6
- Valid successes / failures: 6 / 0
- Valid budget-truncated or cost-exceeded continuations: 6
- Checkpoints with valid labels: 2 of 3
- Empirical values: `null` (0 valid), `1.0` (2/2), and `1.0` (4/4)
- Wilson 95% lower bounds for the labeled checkpoints: approximately `0.342` and `0.510`

The infrastructure failures were Modal connection, sandbox start/install, missing rollout artifacts, or regrade failures. They were not converted to reward zero. Sampling stopped without retrying them after the failures became persistent.

## Failure Audit

The stored records predate explicit failure-stage fields, so the stages below were reconstructed from Harbor results and local artifacts. `T/P/C` means trajectory, canonical `model.patch`, and checkpoint phase result.

| Checkpoint / branch | Stage | T/P/C | Calls / model cost | Host wall time | Recovery |
|---|---|---:|---:|---:|---|
| `resume-001-step-0005 / branch-000` | regrade failure | yes/yes/yes | 15 / `$0.017237316` | rollout 184.615s; regrade 389.942s | regrade-only |
| `resume-001-step-0005 / branch-001` | rollout execution failure | no/no/no | unknown | 63.066s | full rollout required |
| `resume-001-step-0005 / branch-002` | rollout execution failure | no/no/no | unknown | 63.051s | full rollout required |
| `resume-001-step-0005 / branch-003` | rollout execution failure | no/no/no | unknown | 61.592s | full rollout required |
| `branching-001-step-0005 / branch-001` | rollout execution failure | no/no/no | unknown | 551.911s | full rollout required |
| `branching-001-step-0005 / branch-002` | artifact retrieval failure | yes/no/yes | 15 / `$0.019475232` | rollout 655.735s; regrade 185.078s | unrecoverable without canonical patch |

The last row's terminal symptom was a replay failure, but replay reported no source patch. Under the strict artifact gate it is an artifact retrieval failure, not a regrade-only candidate. Two environment-start records contain an 1800-second timeout message despite approximately 63-second persisted host spans; this report uses the observable timestamps and does not infer missing time.

The reliability update now persists verified rollout-complete state before regrade, retries a failed regrade without repeating the model continuation, rejects incomplete artifacts, propagates shell pipeline failures, records stage-specific timing where observable, and caps attempts per branch. It is not retroactive: recovering the one old regrade-only branch requires explicitly constructing a state record from its audited artifacts or a dedicated migration, rather than silently rerunning it.

## Cost Accounting

- Shared prefix model cost, counted once per checkpoint: `$0.007029516`
- Recorded incremental model cost for six valid continuations: `$0.090570780`
- Additional recoverable model cost from two unscored continuations: `$0.036712548`
- Known model-cost lower bound including shared prefixes: `$0.134312844`
- Modal and pristine-regrade monetary cost: unavailable
- Exact total model cost: unavailable because some infrastructure failures did not preserve phase accounting

One continuation exceeded the `$0.02` soft cost limit by approximately `$0.00100642`. This is consistent with the documented pre-request limit semantics: the final request can overshoot. No budget was raised during the run.

## Estimator Evaluation

- Feature rows exported: 3
- Checkpoints eligible for supervised evaluation: 2
- Valid Bernoulli outcomes: 6, all successful
- Constant training prediction: `1.0`
- Exploratory training Brier score: `0.0`
- Exploratory training ECE: `0.0`
- Logistic estimator: unavailable because the training outcomes contain one class
- AUROC: undefined because no valid failure outcome exists
- Ranking: undefined because both labeled checkpoints have the same empirical value
- Independent validation: unavailable because all checkpoints belong to one task group
- LLM critic: not called

The zero training Brier/ECE values are descriptive in-sample results from a degenerate all-success dataset. They are not evidence of calibration or generalization.
