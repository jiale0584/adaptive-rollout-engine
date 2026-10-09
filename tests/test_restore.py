from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from adaptive_rollout.checkpoint import create_checkpoint
from adaptive_rollout.restore import restore_repository
from adaptive_rollout.sandbox_runner import (
    _exclude_startup_untracked,
    _startup_untracked,
)


class RestoreRepositoryTest(unittest.TestCase):
    def test_explicitly_cleans_fresh_runtime_files_before_restore(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "fixture@example.com"],
                cwd=repo,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Fixture"], cwd=repo, check=True
            )
            (repo / "tracked.txt").write_text("base\n")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)

            checkpoint = root / "checkpoint"
            (repo / "checkpoint.txt").write_text("state\n")
            create_checkpoint(
                checkpoint,
                agent_state={"messages": []},
                step=1,
                task_id="task",
                run_id="run",
                repo_root=repo,
            )
            (repo / "checkpoint.txt").unlink()
            (repo / "runtime.aof").write_text("generated\n")

            with self.assertRaisesRegex(ValueError, "pristine working tree"):
                restore_repository(checkpoint, repo)
            restore_repository(checkpoint, repo, clean_target=True)

            self.assertFalse((repo / "runtime.aof").exists())
            self.assertEqual((repo / "checkpoint.txt").read_text(), "state\n")

    def test_excludes_startup_artifacts_only_after_restore(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "fixture@example.com"],
                cwd=repo,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Fixture"], cwd=repo, check=True
            )
            (repo / "tracked.txt").write_text("base\n")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
            checkpoint = root / "checkpoint"
            create_checkpoint(
                checkpoint,
                agent_state={"messages": []},
                step=1,
                task_id="task",
                run_id="run",
                repo_root=repo,
            )
            (repo / "runtime[1].aof").write_text("generated\n")

            startup_untracked = _startup_untracked(repo)
            restore_repository(checkpoint, repo, clean_target=True)
            _exclude_startup_untracked(repo, startup_untracked)
            (repo / "runtime[1].aof").write_text("generated again\n")

            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertEqual(startup_untracked, ["runtime[1].aof"])
            self.assertEqual(status, "")


if __name__ == "__main__":
    unittest.main()
