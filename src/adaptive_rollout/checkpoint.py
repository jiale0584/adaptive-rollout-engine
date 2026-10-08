from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CHECKPOINT_VERSION = 1


def _run_git(
    repo_root: Path,
    *args: str,
    text: bool = True,
) -> str | bytes:
    result = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
        text=text,
    )
    return result.stdout


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def find_repo_root(cwd: str | Path = ".") -> Path:
    cwd = Path(cwd).resolve()
    candidates = [cwd]
    for fallback in (Path("/app"), Path("/testbed")):
        if fallback != cwd:
            candidates.append(fallback)

    for candidate in candidates:
        result = subprocess.run(
            ["git", "-C", str(candidate), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return Path(result.stdout.strip()).resolve()

    raise RuntimeError(
        "Git repository not found in: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def _write_patch(
    repo_root: Path,
    path: Path,
    *git_args: str,
) -> None:
    data = _run_git(
        repo_root,
        *git_args,
        text=False,
    )

    assert isinstance(data, bytes)
    path.write_bytes(data)


def _collect_untracked_files(repo_root: Path) -> list[str]:
    raw = _run_git(
        repo_root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "-z",
        text=False,
    )

    assert isinstance(raw, bytes)

    if not raw:
        return []

    return [
        item.decode("utf-8", errors="surrogateescape")
        for item in raw.split(b"\0")
        if item
    ]


def _write_untracked_archive(
    repo_root: Path,
    archive_path: Path,
    files: list[str],
) -> None:
    with tarfile.open(archive_path, "w:gz") as tar:
        for relative_path in files:
            source = repo_root / relative_path

            if source.exists() or source.is_symlink():
                tar.add(
                    source,
                    arcname=relative_path,
                    recursive=False,
                )


def create_checkpoint(
    checkpoint_dir: str | Path,
    *,
    agent_state: dict[str, Any],
    step: int,
    task_id: str,
    run_id: str,
    repo_root: str | Path | None = None,
) -> Path:
    checkpoint_dir = Path(checkpoint_dir).resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=False)

    if repo_root is None:
        repo = find_repo_root()
    else:
        repo = find_repo_root(repo_root)

    base_commit = str(
        _run_git(
            repo,
            "rev-parse",
            "HEAD",
        )
    ).strip()

    status = str(
        _run_git(
            repo,
            "status",
            "--short",
        )
    )

    agent_state_path = checkpoint_dir / "agent_state.json"
    staged_patch_path = checkpoint_dir / "staged.patch"
    unstaged_patch_path = checkpoint_dir / "unstaged.patch"
    untracked_archive_path = checkpoint_dir / "untracked.tar.gz"
    git_status_path = checkpoint_dir / "git_status.txt"

    agent_state_path.write_text(
        json.dumps(
            agent_state,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    git_status_path.write_text(
        status,
        encoding="utf-8",
    )

    # HEAD -> index
    _write_patch(
        repo,
        staged_patch_path,
        "diff",
        "--binary",
        "--cached",
        "HEAD",
    )

    # index -> working tree
    _write_patch(
        repo,
        unstaged_patch_path,
        "diff",
        "--binary",
    )

    untracked_files = _collect_untracked_files(repo)

    _write_untracked_archive(
        repo,
        untracked_archive_path,
        untracked_files,
    )

    manifest = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id,
        "run_id": run_id,
        "step": step,
        "repo": {
            "base_commit": base_commit,
            "untracked_files": untracked_files,
        },
        "agent": {
            "api_calls": (
                agent_state
                .get("info", {})
                .get("model_stats", {})
                .get("api_calls")
            ),
            "cost_usd": (
                agent_state
                .get("info", {})
                .get("model_stats", {})
                .get("instance_cost")
            ),
            "message_count": len(
                agent_state.get("messages", [])
            ),
        },
        "files": {
            "agent_state.json": _sha256(agent_state_path),
            "staged.patch": _sha256(staged_patch_path),
            "unstaged.patch": _sha256(unstaged_patch_path),
            "untracked.tar.gz": _sha256(untracked_archive_path),
            "git_status.txt": _sha256(git_status_path),
        },
    }

    manifest_path = checkpoint_dir / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return checkpoint_dir


def load_checkpoint(
    checkpoint_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_dir = Path(checkpoint_dir).resolve()

    manifest_path = checkpoint_dir / "manifest.json"
    agent_state_path = checkpoint_dir / "agent_state.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    agent_state = json.loads(
        agent_state_path.read_text(encoding="utf-8")
    )

    expected_files = manifest.get("files", {})

    for filename, expected_sha256 in expected_files.items():
        path = checkpoint_dir / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint file missing: {path}"
            )

        actual_sha256 = _sha256(path)

        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Checkpoint file corrupted: {filename}"
            )

    return manifest, agent_state
