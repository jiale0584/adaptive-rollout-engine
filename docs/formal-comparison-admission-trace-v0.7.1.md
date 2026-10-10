# TRACE v0.7.1 Infrastructure Exclusion Amendment

Date: 2026-10-10

Status: `FROZEN_INFRASTRUCTURE_EXCLUSION`

This amendment permanently excludes the two ProtonMail WebClients tasks from the v0.7 expansion without replacement. The decision follows repeated pre-model Agent startup failures caused by an unusable `pydantic_core` native module in the ProtonMail Alpine images. It is an infrastructure exclusion, not a reward-based selection decision. No ProtonMail rollout reward was observed.

The original `configs/expanded-comparison-trace-v0.7.json`, its ordered 27-task list, selection hash `822ebd27d7e1663d5e1715f73a7a188717e24bf0e04a5527261c716d98e85cff`, and all failed jobs remain unchanged. The amendment is `configs/expanded-comparison-trace-v0.7.1.json`; it pins the parent file SHA-256 `158982bd4727de37a8c18957569ac16707ce4e1302c85950f178b87f3a2a4d55` and identifies the failed and cancelled image Actions runs.

## Excluded Tasks

- `instance_protonmail__webclients-e7f3f20c8ad86089967498632ace73c1157a9d51`
- `instance_protonmail__webclients-c5a2089ca2bfe9aa1d85a664b8ad87ef843a1c9c`

Their six failed Checkpoint units are moved from the active job set into the amended Ledger's `excluded_jobs`; their Harbor jobs and errors remain evidence. No replacement task is admitted. Suites `v0.7-b01` and `v0.7-b05` continue with two tasks. The other seven Suites are unchanged.

## Revised Scale

- New v0.7.1 evaluation: 25 tasks, 135 Strategy-Seed configurations, 375 Task-Strategy-Seed observations, and 2,250 Actions.
- Combined with v0.6: 28 independent tasks, 150 configurations, 420 observations, and 2,520 Actions.
- New formal hard envelope: 27,000 Calls, USD 67.50, 4,050,000 seconds, 2.625B input tokens, and 262.5M output tokens.
- Checkpoint preparation envelope: 900 Calls, USD 2.25, and 135,000 seconds.

Every included task retains six Actions per Strategy-Seed and the original per-Action budgets. The two-task Suites therefore use 12 Actions and two-thirds of the three-task Suite total budget per configuration. The algorithms, estimator, model, sampling, Seeds, checkpoint steps, verifier, per-task budgets, and maximum two Rollouts per configuration are unchanged.

The 71 valid completed Checkpoint preparations are reused without modification. Only the four failed non-Proton preparation units are eligible for recovery. Formal execution retains the 30-configuration and 60-Rollout ceilings, with reduction only after actual capacity or API rate-limit evidence.
