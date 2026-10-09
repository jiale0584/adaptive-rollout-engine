# Alibaba Agent Sandbox Migration

## Verified Integration

- Region: `cn-hangzhou`.
- Harbor: `0.24.0` with its built-in E2B environment extended by `AlibabaE2BEnvironment`.
- E2B Python SDK: pinned externally in Harbor's tool environment to `2.31.0`.
- Authentication and template lookup work through the official Hangzhou E2B-compatible endpoint.
- Provider selection is explicit through `--sandbox-provider` or the dataset `sandbox_provider` field. Modal remains supported.
- Harbor's environment hash is retained in a short template alias, so successful task templates are reused across prefix, branch, and regrade jobs.
- Both locked Sampling 002 images were mirrored and Agent-preinstalled by GitHub Actions. They were used for real Harbor prefix runs; Element also passed two independently restored continuations and pristine regrades.

## Compatibility Adapter

Alibaba differs from upstream E2B in two ways observed during real SWE-bench template preparation:

1. Template names are limited to 64 characters. Harbor's default alias includes the full task environment name and exceeded this limit.
2. A template accepts only one build. Harbor's generic two-attempt build retry hides the original error behind a subsequent `409` response.

The adapter changes only template naming and build submission. Sandbox creation, command execution, file transfer, lifecycle cleanup, and Harbor artifact handling remain the upstream Harbor implementation.

Alibaba's dynamic network update API has conflicting documentation and should not be treated as a security boundary until it is verified on a running task sandbox. The task image, Agent, checkpoint, and verifier path do not depend on native snapshots; each branch restores repository and Agent state into a fresh sandbox.

## Registry Preparation

Alibaba injects `envd` into non-official images and needs permission to push the resulting image. Public pull access to `ghcr.io/scaleapi` is insufficient. Create a writable registry in Hangzhou, place these values only in `~/secrets.env`, and never commit them:

```bash
ARE_ALIBABA_IMAGE_REGISTRY=registry.cn-hangzhou.aliyuncs.com/NAMESPACE
ARE_TEMPLATE_REGISTRY_USERNAME=USERNAME
ARE_TEMPLATE_REGISTRY_PASSWORD=PASSWORD
```

Mirror selected task images:

```bash
set -a
source ~/secrets.env
set +a
uv run are-prepare-alibaba-images \
  --task instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan \
  --task instance_flipt-io__flipt-02e21636c58e86c51119b63e0fb5ca7b813b07b1
```

The command uses a temporary Docker configuration for login and removes it on exit. Large SWE-bench images should instead use `.github/workflows/mirror-element-image.yml`, which copies only `linux/amd64` with Skopeo and builds the Agent dependency layer remotely. The adapter deterministically maps the task's original image name to the configured registry prefix and passes credentials to Alibaba's template builder.

## Resume Command

```bash
set -a
source ~/secrets.env
set +a
uv run are-run \
  --task instance_element-hq__element-web-1077729a19c0ce902e713cf6fab42c91fb7907f1-vnan \
  --job-name prefix-values-sampling-002-element-alibaba-registry-001 \
  --out runs/prefix-values-sampling-002 \
  --prepare-checkpoint-steps 3,7,12 \
  --sampling-config '{"temperature":0.7}' \
  --sandbox-provider alibaba-e2b
```

Keep concurrency at one until template creation, checkpoint export, two independent branches, and pristine regrade succeed. Sandbox billing must be taken from the Alibaba console; the current local records separately report model cost and wall-clock timing but do not claim an unobserved sandbox charge.

## Verified Canary

On 2026-10-08 the Element task completed a real prefix run on Alibaba Agent Sandbox:

- Checkpoints: calls 3, 7, and 12, all hash-validated with one shared source run.
- Prefix calls/tokens/cost: 12 calls, 108,649 input, 92,544 cached, 2,574 output, `$0.004237782`.
- Phase A environment/setup/Agent/verifier: 1.92 s / 1.22 s / 28.14 s host Agent span / 101.46 s.
- Two continuations from step 7 restored independently in 1.56 s and 1.44 s.
- Both continuations used the full 15-call suffix budget and received rollout and pristine-regrade reward `0.0`.
- Suffix model cost: `$0.009487866` and `$0.011469522`; measured prefix-plus-suffix total: `$0.023007546`.
- One empty-patch regrade was retried without rerunning its paid model continuation after fixing empty-patch validation.

These two failures validate the infrastructure and produce real negative prefix-value outcomes, but they are a separate minimal canary and not the locked six-cell Sampling 002 Phase B.

On 2026-10-09 the Flipt task completed its real prefix run on the first attempt:

- GitHub Actions run `37866937212` prepared and verified the `linux/amd64` ACR image in 9 minutes 45 seconds.
- Checkpoints at calls 3, 7, and 12 are hash-validated, independently addressable, and share source run `prefix-values-sampling-002-flipt-alibaba-registry-001`.
- Prefix calls/tokens/cost: 12 calls, 114,694 input, 98,816 cached, 1,506 output, `$0.007163496`.
- Harbor wall time was 414.52 seconds, including 380.01 seconds of first template/environment setup. Checkpoint Agent time was 15.41 seconds.
- The empty patch and verifier reward `0.0` were retained as a valid task outcome. No retry was used.
- The strict six-cell dry-run reports `ready_for_collection=true`; Phase B was not started.

Later Flipt verification exposed another Alibaba compatibility difference: sandbox commands did not inherit the task image's `/usr/local/go/bin` PATH entry. This made both Agent-side `go` commands and Harbor verifier scripts report `go: command not found`, while the task harness converted the verifier failure into numeric reward zero. `AlibabaE2BEnvironment.exec` now explicitly prepends `/usr/local/go/bin` while preserving the sandbox PATH. Pristine regrade validation also rejects explicit `command not found` stderr so future toolchain failures are recorded as recoverable verifier infrastructure failures rather than task labels.

## Official References

- <https://help.aliyun.com/zh/functioncompute/e2b-sdk-integration-parameter-description>
- <https://help.aliyun.com/zh/functioncompute/usage-constraints-of-fc-agent-sandbox>
- <https://help.aliyun.com/zh/functioncompute/e2b-sdk-compatible-api-list>
- <https://help.aliyun.com/zh/functioncompute/build-a-custom-image-template>
