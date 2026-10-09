from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from adaptive_rollout.checkpoint import find_repo_root, load_checkpoint


def _run_git(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip()
        command = " ".join(("git", *args))
        raise RuntimeError(f"Restore command failed ({command}): {detail}") from exc

    return result.stdout


def _restore_untracked_files(
    archive_path: Path,
    repo_root: Path,
    expected_files: list[str],
) -> None:
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        member_names = [member.name for member in members]

        if (
            len(member_names) != len(set(member_names))
            or set(member_names) != set(expected_files)
        ):
            raise ValueError(
                "Checkpoint untracked archive does not match its manifest"
            )

        for member in members:
            relative_path = PurePosixPath(member.name)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(
                    f"Unsafe path in checkpoint untracked archive: {member.name}"
                )

            destination = repo_root.joinpath(*relative_path.parts)
            for parent in destination.parents:
                if parent == repo_root:
                    break
                if parent.is_symlink():
                    raise ValueError(
                        "Cannot restore through a symlinked directory: "
                        f"{member.name}"
                    )

            archive.extract(member, path=repo_root, filter="data")


def restore_repository(
    checkpoint_dir: str | Path,
    repo_root: str | Path,
    *,
    clean_target: bool = False,
) -> Path:
    """Restore a validated checkpoint into a pristine repository at its base commit."""
    checkpoint_path = Path(checkpoint_dir).resolve()
    manifest, _ = load_checkpoint(checkpoint_path)
    repo = find_repo_root(repo_root)

    base_commit = manifest.get("repo", {}).get("base_commit")
    if not isinstance(base_commit, str) or not base_commit:
        raise ValueError("Checkpoint manifest is missing repo.base_commit")

    current_head = _run_git(repo, "rev-parse", "HEAD").strip()
    if current_head != base_commit:
        raise ValueError(
            "Restore target HEAD does not match checkpoint base commit: "
            f"expected {base_commit}, got {current_head}"
        )

    status = _run_git(repo, "status", "--porcelain", "--untracked-files=all")
    if status and clean_target:
        _run_git(repo, "reset", "--hard", "HEAD")
        _run_git(repo, "clean", "-fd")
        status = _run_git(repo, "status", "--porcelain", "--untracked-files=all")
    if status:
        raise ValueError(
            "Restore target must have a pristine working tree; found existing changes"
        )

    untracked_files = manifest.get("repo", {}).get("untracked_files", [])
    if not isinstance(untracked_files, list) or not all(
        isinstance(path, str) for path in untracked_files
    ):
        raise ValueError("Checkpoint manifest has invalid repo.untracked_files")

    staged_patch = checkpoint_path / "staged.patch"
    unstaged_patch = checkpoint_path / "unstaged.patch"

    if staged_patch.stat().st_size:
        _run_git(repo, "apply", "--index", str(staged_patch))
    if unstaged_patch.stat().st_size:
        _run_git(repo, "apply", str(unstaged_patch))

    _restore_untracked_files(
        checkpoint_path / "untracked.tar.gz",
        repo,
        untracked_files,
    )

    return repo
