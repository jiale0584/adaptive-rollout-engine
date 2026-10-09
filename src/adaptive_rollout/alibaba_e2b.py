from __future__ import annotations

import hashlib
import os

from e2b import AsyncTemplate, Template
from harbor.environments.e2b import E2BEnvironment


class AlibabaE2BEnvironment(E2BEnvironment):
    """E2B adapter for Alibaba's 64-character template-name limit."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        image_prefix = os.environ.get("ARE_ALIBABA_IMAGE_REGISTRY", "").rstrip("/")
        if image_prefix and self.task_env_config.docker_image:
            image_name = self.task_env_config.docker_image.rsplit("/", 1)[-1]
            self.task_env_config.docker_image = f"{image_prefix}/{image_name}"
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
