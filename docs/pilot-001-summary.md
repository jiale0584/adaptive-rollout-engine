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

The infrastructure failures were Modal connection, sandbox start, log download, or regrade failures. They were not converted to reward zero. Sampling stopped without retrying them after the failures became persistent.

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
