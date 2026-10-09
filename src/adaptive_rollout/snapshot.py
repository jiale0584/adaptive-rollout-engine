from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from adaptive_rollout.checkpoint import load_checkpoint


_DIFF_PATH = re.compile(rb"^diff --git a/(.+?) b/", re.MULTILINE)


def _changed_paths(patch: bytes) -> set[bytes]:
    return set(_DIFF_PATH.findall(patch))


def _untracked_patch(checkpoint: Path, expected_files: list[str]) -> bytes:
    if not expected_files:
        return b""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        with tarfile.open(checkpoint / "untracked.tar.gz", "r:gz") as archive:
            members = archive.getmembers()
            names = [member.name for member in members]
            if len(names) != len(set(names)) or set(names) != set(expected_files):
                raise ValueError("Checkpoint untracked archive does not match its manifest")
            for member in members:
                relative = PurePosixPath(member.name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe checkpoint path: {member.name}")
            archive.extractall(root, members=members, filter="data")
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
        return subprocess.run(
            ["git", "-C", str(root), "diff", "--cached", "--binary"],
            check=True,
            capture_output=True,
        ).stdout


def export_checkpoint_patch(checkpoint_path: Path, output_path: Path) -> dict[str, Any]:
    """Export an exact checkpoint Patch without executing future trajectory steps."""
    checkpoint = checkpoint_path.resolve()
    manifest, _ = load_checkpoint(checkpoint)
    staged = (checkpoint / "staged.patch").read_bytes()
    unstaged = (checkpoint / "unstaged.patch").read_bytes()
    overlap = _changed_paths(staged) & _changed_paths(unstaged)
    if overlap:
        paths = ", ".join(sorted(path.decode(errors="replace") for path in overlap))
        raise ValueError(f"Cannot combine overlapping staged and unstaged diffs: {paths}")
    untracked_files = manifest.get("repo", {}).get("untracked_files", [])
    if not isinstance(untracked_files, list) or not all(
        isinstance(path, str) for path in untracked_files
    ):
        raise ValueError("Checkpoint manifest has invalid repo.untracked_files")
    patch_parts = [part for part in (staged, unstaged) if part]
    untracked = _untracked_patch(checkpoint, untracked_files)
    if untracked:
        patch_parts.append(untracked)
    patch = b"".join(
        part if part.endswith(b"\n") else part + b"\n" for part in patch_parts
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(patch)
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_step": manifest["step"],
        "base_commit": manifest["repo"]["base_commit"],
        "patch_bytes": len(patch),
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
        "untracked_files": untracked_files,
    }


def write_replay_source_job(task_id: str, patch_path: Path, job_dir: Path) -> Path:
    """Create the minimal Harbor source artifact accepted by PatchReplayAgent."""
    trial = job_dir / f"instance_snapshot__{hashlib.sha256(task_id.encode()).hexdigest()[:8]}"
    agent = trial / "agent"
    agent.mkdir(parents=True, exist_ok=False)
    target = agent / "model.patch"
    target.write_bytes(patch_path.read_bytes())
    (trial / "result.json").write_text(
        json.dumps({"task_name": f"swebench-pro/{task_id}"}, indent=2),
        encoding="utf-8",
    )
    return job_dir
