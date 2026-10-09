# Budget-Aware Rollout Controller v1

## Implemented Runtime

The first executable Budget-Aware Controller connects checkpoint-visible features, a budget-conditioned estimator, Fixed/Adaptive decisions, independent Alibaba continuations, Harbor verification, pristine regrade, and observed resource accounting.

Entry point:

```bash
set -a; source ~/secrets.env; set +a
uv run are-run-controller --config configs/controller-acceptance-001.json
```

`adaptive_rollout.controller_runtime.run_controller` performs the online loop:

1. Validate and fingerprint only configured or already produced checkpoints.
2. Extract checkpoint-visible features for the proposed segment budget.
3. Query the budget-conditioned estimator without reading future jobs or rewards.
4. Persist the selected action and all estimate inputs before launch.
5. Call `run_checkpoint_continuation` to restore the checkpoint in a fresh Alibaba sandbox.
6. Wait for Agent completion and pristine Patch regrade.
7. Update calls, input/output tokens, observed model cost, end-to-end wall budget, branch state, and rewards.
8. Make the next decision or stop.

Every paid action has a durable rollout-state path. Existing runner safeguards permit regrade-only recovery after a verified rollout. An infrastructure failure writes append-only stage and partial-resource metadata under `failures/` but does not write the final Controller result, so rerunning the same configuration can reuse that action state. A later completed result includes prior failure events and separately totals measured failed-attempt wall overhead. V1 does not yet reconstruct a partially completed multi-action scheduler after every possible host interruption.

## Legal Actions

`BRANCH` starts a new independent continuation from the candidate's original checkpoint. Multiple branches require distinct action IDs and fresh sandboxes.

`CONTINUE` is offered only after a completed, unsuccessful segment produced a real final checkpoint. It starts another fresh sandbox, restores that exact evolved checkpoint, and allocates a new bounded suffix segment. This is segment-boundary control; the system does not claim arbitrary model-call preemption.

`STOP` launches no Harbor job. It is selected when an action/count/resource bound is reached, no legal action remains, a success satisfies `stop_on_success`, or the best Adaptive score is below threshold.

Aggregate input/output token balances are updated from trajectory usage at each segment boundary. The optional per-call output cap is validated against the Agent's effective `sampling.max_tokens` before execution.

## Value Estimator

`adaptive_rollout.budget_estimator.SmoothedEmpiricalBudgetEstimator` estimates:

`V(s, b) = P(success | checkpoint state s, remaining budget b)`

It uses only completed, binary, explicitly admitted `formal_continuation` records. Dataset paths carry an explicit evidence role. The acceptance configuration includes the prior Step 7 diagnostic dataset as `diagnostic_continuation`; its two records are counted as excluded and never enter the posterior. Sampling 003 stop-time Patch regrades are not continuation files and are not loaded.

The estimator reuses the existing `ConstantPredictor` as its global prevalence baseline. A Beta posterior adds Jeffreys pseudo-counts and configurable prior strength, so one observed success never becomes probability 1. It returns:

- posterior success probability;
- direct exact-cell sample count and successes;
- borrowed cross-budget support count;
- approximate 95% uncertainty interval;
- exact, cross-budget, or global-cold-start source;
- observed applicable call range;
- expected incremental model cost.

Exact cells match task, checkpoint fingerprint, model, complete sampling configuration, call limit, cost limit, and wall limit. Model was added to the offline budget-table grouping key to prevent accidental cross-model pooling. If exact data is absent, other budgets for the same checkpoint/model/sampling policy receive only 0.25 evidence weight. A previously unseen evolved checkpoint uses the global constant cold start.

The current formal history contains 18 observations: 8 successes and 10 failures. The Constant baseline is `0.4444`. This is a runtime signal, not a calibrated predictor; only two task repositories are represented.

Logistic and LLM Critic implementations remain available but are not trained or used by this controller run.

## Allocation Strategies

Both strategies implement the same `BudgetAwareController` interface and run through the same Harbor/accounting loop.

`FixedAllocationController` follows a predeclared ordered plan of candidate/action pairs. It validates that `CONTINUE` is actually legal at that point. Example: `configs/controller-fixed-example.json`.

`AdaptiveAllocationController` scores each currently legal action using:

- posterior success probability;
- uncertainty exploration bonus, reduced after repeated actions;
- explicit cold-start bonus when direct sample support is zero;
- checkpoint-visible readiness from test success, Git status, and tool-use features;
- a small continuation bonus for preserving progress at an evolved checkpoint;
- expected suffix-cost penalty;
- configured minimum score and stop-on-success behavior.

The decision record stores every component and the human-readable reason. It also records shared-prefix cost, but treats it as sunk/reused after checkpoint preparation rather than charging it to every suffix.

## Real Acceptance Run

Configuration: `configs/controller-acceptance-001.json`

Output: `datasets/budget-controller-acceptance-001/controller_run.json`

The run used Flipt Step 3, a 20-call aggregate budget split into at most two 10-call segments. It made the following decisions online:

| Decision | Action | Checkpoint | Estimate source/value | Calls | Reward | Suffix cost |
|---:|---|---|---|---:|---:|---:|
| 0 | BRANCH | Original Step 3, fingerprint `8ccb75e8...` | Cross-budget fallback, `0.4683` | 10 | 0.0 | `$0.005540808` |
| 1 | CONTINUE | Produced Step 13, fingerprint `716bf8cf...` | Global cold start, `0.4630` | 10 | 0.0 | `$0.006578700` |
| 2 | STOP | None | Maximum action/call budget reached | 0 | None | `$0` |

Both Patches were empty and both pristine regrades returned zero. This was expected to be a low-cost execution-chain acceptance, not an effectiveness comparison.

Accounting:

- New model calls: 20
- Input tokens: 377,215
- Cached input tokens: 355,968
- Output tokens: 3,008
- New model cost: `$0.012119508`
- Reused shared-prefix cost: `$0.001901136`
- Budget-matched model-cost total: `$0.014020644`
- Rollout wall time: 439.11 seconds
- Pristine-regrade wall time: 374.79 seconds
- Total measured sandbox wall time: 813.90 seconds
- Reference sandbox cost at `CNY 0.234/hour`: approximately `CNY 0.053`

The acceptance remained below `$0.035` per action and `$0.06` aggregate model-cost limits. Alibaba reported zero active sandboxes afterward.

## Baselines And Fair Comparison

Fixed and Adaptive allocation now have one executable entry point, identical segment runner, verifier, and output schema. A valid comparison must use identical candidate checkpoints, task assignment, model/sampling policy, aggregate calls, model-cost stop line, and verifier policy.

Existing root execution remains available through `are-run`, but it does not yet expose the same root-level call/cost/time controls as checkpoint continuations. It must not be included in a claimed fair comparison until those controls and the unified result schema are added. Root Sampling must pay every root call; Fixed/Adaptive may count a physically reused shared prefix once and must report suffix costs separately.

No offline reward table is used to choose an unexecuted action. Historical formal observations train the estimator; action rewards become visible only after their own Harbor/regrade completes. This run does not claim Adaptive outperforms Fixed or Root.

## Heterogeneous Task Preparation

`configs/controller-heterogeneous-tasks.json` records five statically checked candidates:

| Repository | Language/runtime | Task/test diversity | Alibaba risk |
|---|---|---|---|
| Ansible | Python 3.9 | Inventory behavior, `ansible-test` | Medium |
| NodeBB | JavaScript + Redis | Stateful database operation, Mocha | Medium-high |
| OpenLibrary | Python | MARC binary/XML parser, pytest fixtures | Low |
| qutebrowser | Python + Qt/Xvfb | ELF parser and GUI version model, Hypothesis | High |
| Vuls | Go | SBOM/PURL parsing, `go test` | Low-medium |

For all five, the task metadata, instruction, Dockerfile, solution, verifier scripts, parser, tests, and recorded SHA-256 entries were verified. Dockerfile source images match `task.toml`, and all five GHCR manifests were reachable. None has yet been mirrored, templated, checkpointed, or run in Alibaba. OpenLibrary/Ansible/Vuls should be prepared first; qutebrowser should be the final compatibility canary because of Qt/Xvfb.

## Remaining Limitations

- Eighteen formal observations across two tasks cannot calibrate the estimator or establish ranking quality.
- Exact checkpoint-budget cells generally have one observation; evolved checkpoints use cold start.
- Cost limits remain pre-request soft limits and can overshoot by one request.
- Segment wall limits apply to rollout execution; pristine regrade time is measured afterward, so the aggregate wall budget can overshoot by verification time.
- Aggregate input/output token budgets are checked at segment boundaries, but are not enforced inside an in-flight Agent segment and can overshoot by one segment.
- Bounded concurrent scheduling is implemented and accepted at concurrency 2; see `parallel-controller-acceptance.md`. Larger concurrency levels have not been validated.
- Full host-crash scheduler resume and root-level matched budget controls remain future work.
- Four or more heterogeneous tasks need Phase A checkpoints plus at least three randomized continuations per checkpoint-budget cell before a pilot algorithm comparison; five is preferable for probability fitting.

The next priority is heterogeneous task preparation and replicated crossed-budget data, not a large Controller benchmark or a complex learned policy.
