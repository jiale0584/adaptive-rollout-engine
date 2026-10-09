from __future__ import annotations

import hashlib
import os

from e2b import AsyncSandbox, AsyncTemplate, Template
from harbor.environments.e2b import E2BEnvironment
from harbor.models.task.config import NetworkMode
from tenacity import retry, stop_after_attempt, wait_exponential

from adaptive_rollout.image_refs import alibaba_image_reference


class AlibabaE2BEnvironment(E2BEnvironment):
    """E2B adapter for Alibaba's 64-character template-name limit."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        image_prefix = os.environ.get("ARE_ALIBABA_IMAGE_REGISTRY", "").rstrip("/")
        if image_prefix and self.task_env_config.docker_image:
            agent_version = os.environ.get("ARE_ALIBABA_AGENT_VERSION", "2.4.6")
            self.task_env_config.docker_image = alibaba_image_reference(
                self.task_env_config.docker_image,
                image_prefix,
                agent_version,
            )
            self.__dict__.pop("environment_id", None)
        env_hash = self.environment_id[:8]
        image_hash = hashlib.sha256(
            (self.task_env_config.docker_image or "dockerfile").encode("utf-8")
        ).hexdigest()[:8]
        self._template_name = f"are-{env_hash}-{image_hash}-v5"

    async def exec(self, command: str, *args, **kwargs):
        # Alibaba execs omit image PATH entries such as the Go toolchain. Use a
        # shell export because SDK env overrides do not replace PATH reliably.
        command = f'export PATH="/usr/local/go/bin:$PATH"; {command}'
        return await super().exec(command, *args, **kwargs)

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def _create_sandbox(self):
        metadata = {
            "environment_name": self.environment_name,
            "session_id": self.session_id,
        }
        experiment_id = os.environ.get("ARE_CONTROLLER_EXPERIMENT_ID")
        if experiment_id:
            metadata["are_experiment_id"] = experiment_id
        self._sandbox = await AsyncSandbox.create(
            template=self._template_name,
            metadata=metadata,
            envs=self._startup_env(),
            timeout=86_400,
            allow_internet_access=(
                self.network_policy.network_mode != NetworkMode.NO_NETWORK
            ),
            network=self._sandbox_create_network_options(),
        )

    async def _create_template(self):
        """Build once because Alibaba templates cannot be rebuilt after failure."""
        if self.task_env_config.docker_image:
            username = os.environ.get("ARE_TEMPLATE_REGISTRY_USERNAME")
            password = os.environ.get("ARE_TEMPLATE_REGISTRY_PASSWORD")
            if bool(username) != bool(password):
                raise RuntimeError(
                    "ARE_TEMPLATE_REGISTRY_USERNAME and "
                    "ARE_TEMPLATE_REGISTRY_PASSWORD must be set together"
                )
            template = Template().from_image(
                image=self.task_env_config.docker_image,
                username=username,
                password=password,
            )
        else:
            template = Template(
                file_context_path=str(self.environment_dir),
            ).from_dockerfile(
                dockerfile_content_or_path=str(self._environment_definition_path),
            )

        kwargs = {"template": template, "alias": self._template_name}
        if self._effective_cpus is not None:
            kwargs["cpu_count"] = self._effective_cpus
        if self._effective_memory_mb is not None:
            kwargs["memory_mb"] = self._effective_memory_mb
        await AsyncTemplate.build(**kwargs)
