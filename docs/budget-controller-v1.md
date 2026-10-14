# Budget-Aware Rollout Controller v1

## Implemented Runtime

The executable Budget-Aware Controller connects Root/Fixed/Adaptive decisions, independent Alibaba rollouts, Harbor verification, pristine regrade, and observed resource accounting. Adaptive decisions additionally use checkpoint-visible features and a budget-conditioned estimator.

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

Its frozen prior uses only completed, binary, explicitly admitted `formal_continuation` records. Dataset paths carry an explicit evidence role. The acceptance configuration includes the prior Step 7 diagnostic dataset as `diagnostic_continuation`; its two records are counted as excluded and never enter the posterior. Sampling 003 stop-time Patch regrades are not continuation files and are not loaded. During a Controller run, newly verified binary outcomes are added as run-local exact evidence after completion and are replayed from persisted observations on resume.

The estimator reuses the existing `ConstantPredictor` as its global prevalence baseline. A Beta posterior adds Jeffreys pseudo-counts and configurable prior strength, so one observed success never becomes probability 1. It returns:

- posterior success probability;
- direct exact-cell sample count and successes;
- borrowed cross-budget support count;
- approximate 95% uncertainty interval;
- exact, cross-budget, or global-cold-start source;
- observed applicable call range;
- expected incremental model cost.

Exact cells match task, checkpoint fingerprint, model, complete sampling configuration, call limit, cost limit, and wall limit. Model was added to the offline budget-table grouping key to prevent accidental cross-model pooling. If exact data is absent, an optional hash-pinned Logistic artifact predicts from the checkpoint-visible feature schema while the empirical records still supply expected cost and support metadata. Without a configured model or complete features, other-budget and global-constant fallbacks remain available and record an explicit fallback reason.

The current formal history contains 18 observations: 8 successes and 10 failures. The Constant baseline is `0.4444`. This is a runtime signal, not a calibrated predictor; only two task repositories are represented.

The decision estimate records the probability source, model version, fallback reason, direct and borrowed sample counts, and expected cost. Exact empirical evidence, including run-local observations, takes precedence over Logistic output. LLM Critic remains offline-only.

An exploratory run enables the checked artifact explicitly; formal runs require the same SHA-256 pin:

```json
"logistic_model": {
  "path": "../evidence/posthoc-prefix-estimator-v1/runtime_model.json",
  "sha256": "08b4a54cb0e7eaa27c8ec460120780760dc34df998cd69c7ca0b315851c21375"
}
```

That artifact is a full-data post-hoc fit. It is suitable for integration replay and future preregistered shadow use, not evaluation on the r3 observations that trained it. Predictive claims remain based on the separate leave-one-repository-out results.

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

The run used Flipt Step 3 and at most two 10-call suffix segments. Under the current complete-experiment semantics, its configuration provides 23 calls, `$0.035`, and 3,000 seconds so the reused three-call, `$0.001901136`, 414.52-second prefix and both suffix reservations fit before execution. It made the following decisions online:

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

Root, Fixed, and Adaptive allocation now have one executable entry point, identical scheduler, verifier, retry/cleanup policy, and `are-controller-run-v0.2` output schema. A valid comparison must use identical task assignment, model/sampling policy, aggregate calls, model-cost and wall stop lines, and verifier policy.

Root Sampling pays every call from a pristine task. Fixed/Adaptive count a physically reused shared prefix once and report suffix costs separately. Root launch is journaled before the paid rollout: after an ambiguous host interruption, the runner will not automatically issue a duplicate model rollout, while a verified completed rollout can resume with regrade only.

The first real Root acceptance used `configs/root-openlibrary-acceptance-001.json`. Its single OpenLibrary action stopped at the configured three-call limit, cost `$0.001097814`, produced an empty patch, and received pristine reward 0.0 without infrastructure failures. Total rollout plus regrade wall was 58.08 seconds and cleanup reported zero residual sandboxes. This validates the path and accounting, not comparative performance.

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

For all five, the task metadata, instruction, Dockerfile, solution, verifier scripts, parser, tests, and recorded SHA-256 entries were verified. GitHub Actions run `37916144880` produced Agent-ready Alibaba images, and `datasets/task-environment-preparation-003.json` records successful template creation, sandbox startup, and empty-patch Harbor verification for every task. Each expected empty patch received reward 0.0 and cleanup reported zero residual sandboxes. Step 3/7/12 checkpoints have not yet been prepared.

## Remaining Limitations

- Eighteen formal observations across two tasks cannot calibrate the estimator or establish ranking quality.
- Exact checkpoint-budget cells generally have one observation; evolved checkpoints use cold start.
- Cost limits remain pre-request soft limits and can overshoot by one request.
- Action wall limits reserve post-rollout time for patch export and pristine regrade; external shutdown latency can still cause small wall-time overruns.
- Aggregate input/output token budgets are checked at segment boundaries, but are not enforced inside an in-flight Agent segment and can overshoot by one segment.
- Bounded concurrent scheduling is implemented and accepted at concurrency 2; see `parallel-controller-acceptance.md`. Larger concurrency levels have not been validated.
- Completed-action scheduler resume and conservative Root launch recovery are implemented; arbitrary process death during every scheduler mutation is not fully transactional.
- Four or more heterogeneous tasks need Phase A checkpoints plus at least three randomized continuations per checkpoint-budget cell before a pilot algorithm comparison; five is preferable for probability fitting.

The next priority is heterogeneous checkpoint preparation and replicated crossed-budget data, not a large Controller benchmark or a complex learned policy.
