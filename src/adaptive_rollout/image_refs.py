from __future__ import annotations

import hashlib


def alibaba_image_reference(
    source_image: str, image_prefix: str, agent_version: str = "2.4.6"
) -> str:
    image_name = source_image.rsplit("/", 1)[-1]
    repository, source_tag = image_name.rsplit(":", 1)
    task_hash = hashlib.sha256(source_tag.encode()).hexdigest()[:24]
    return (
        f"{image_prefix.rstrip('/')}/{repository}:"
        f"are-agent-{agent_version}-{task_hash}"
    )
