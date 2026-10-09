from __future__ import annotations

import hashlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from adaptive_rollout.snapshot import export_checkpoint_patch, write_replay_source_job


class SnapshotExportTest(unittest.TestCase):
    def test_exports_tracked_and_untracked_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            unstaged = (
                b"diff --git a/app.txt b/app.txt\n"
                b"index 257cc56..3bd1f0e 100644\n"
                b"--- a/app.txt\n+++ b/app.txt\n"
                b"@@ -1 +1 @@\n-foo\n+bar\n"
            )
            (checkpoint / "staged.patch").write_bytes(b"")
            (checkpoint / "unstaged.patch").write_bytes(unstaged)
            (checkpoint / "git_status.txt").write_text(" M app.txt\n?? new.txt\n")
            (checkpoint / "agent_state.json").write_text("{}")
            with tarfile.open(checkpoint / "untracked.tar.gz", "w:gz") as archive:
                source = root / "new.txt"
                source.write_text("new\n")
                archive.add(source, arcname="new.txt")
            files = {}
            for name in (
                "agent_state.json",
                "staged.patch",
                "unstaged.patch",
                "untracked.tar.gz",
                "git_status.txt",
            ):
                files[name] = hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
            (checkpoint / "manifest.json").write_text(
                json.dumps(
                    {
                        "checkpoint_version": 1,
                        "task_id": "task",
                        "run_id": "run",
                        "step": 5,
                        "repo": {
                            "base_commit": "abc",
                            "untracked_files": ["new.txt"],
                        },
                        "agent": {"api_calls": 5, "cost_usd": 0},
                        "files": files,
                    }
                )
            )
            output = root / "model.patch"
            metadata = export_checkpoint_patch(checkpoint, output)
            text = output.read_text()
            self.assertIn("diff --git a/app.txt b/app.txt", text)
            self.assertIn("diff --git a/new.txt b/new.txt", text)
            self.assertEqual(metadata["patch_bytes"], output.stat().st_size)

            source_job = write_replay_source_job("task", output, root / "source-job")
            self.assertEqual(
                next(source_job.glob("instance_*/agent/model.patch")).read_bytes(),
                output.read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
