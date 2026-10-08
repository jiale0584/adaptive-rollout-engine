# Prefix Value Sampling 002 Plan

This plan is pre-registered before observing any outcomes. It does not authorize a paid run by itself.

## Selection Rule

1. Exclude the repository already represented by Pilot 001 (`ansible/ansible`).
2. Sort remaining repository names case-insensitively and take the first three repositories.
3. Within each repository, take the lexicographically first task ID.
4. Assign checkpoint depths 3, 7, and 12 in repository order.
5. Do not replace a task based on rollout, verifier, or estimator outcome.

Locked tasks:

| Repository | Task ID | Depth |
|---|---|---:|
| `element-hq/element-web` | `instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan` | 3 |
| `flipt-io/flipt` | `instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1` | 7 |
| `future-architect/vuls` | `instance_future-architect__vuls-01441351c3407abfc21c48a38e28828e1b504e0c` | 12 |

All three local task manifests use schema 1.4, medium/debugging classification, 3000-second agent/verifier limits, 1800-second build limits, Linux, 1 CPU, 4096 MB memory, and 10240 MB storage. No checkpoint currently exists for these tasks.

## Proposed Collection

- One checkpoint per task at its locked depth.
- Four independent continuations per checkpoint, 12 requested outcomes total.
- DeepSeek Flash with temperature `0.7`.
- Per continuation: 15 additional calls, `$0.02` pre-request soft model-cost limit, and 1800 seconds.
- At most two attempts per branch.
- Pristine regrade for every rollout with complete artifacts.
- LLM critic disabled during collection and baseline evaluation.

The value target is `P(pristine_regrade_reward == 1.0 | checkpoint, model, temperature=0.7, 15-call/$0.02/1800s remaining budget)`. Infrastructure failures are excluded, not labeled zero. A successful patch at a budget limit remains a budget-truncated patch success, distinct from natural terminal success.

## Cost And Job Envelope

- Configured continuation model-cost limits total `$0.24`, excluding prefix generation and possible final-request overshoot.
- Prefix generation requests are bounded by the three checkpoint depths: 22 calls total. Their dollar cost is unknown before provider usage is observed.
- Continuation requests are bounded by 180 calls before retries. Failed attempts can add usage, so no hard dollar ceiling can be claimed from the current pre-request limits.
- The no-retry path uses up to 27 Modal jobs: 3 checkpoint jobs, 12 continuation jobs, and 12 regrades.
- With one retry allowed for every branch, the upper job count is 39 when each failed attempt adds one replacement job. Monetary Modal/regrade cost is unavailable and must be checked separately before launch.

## Validity Gates

Before launch, dry-run the local config and record its checkpoint fingerprints, exact task IDs, model, sampling configuration, budgets, continuation count, and retry cap. After collection, require the evaluation manifest to report all three task groups and depths, one budget configuration, one sampling configuration, and the valid-continuation rate.

This design varies task and checkpoint depth together, so depth effects are confounded with task effects. The batch broadens task and depth coverage but cannot identify a causal effect of depth. Any replacement or budget change requires a new plan version before outcomes are inspected.
