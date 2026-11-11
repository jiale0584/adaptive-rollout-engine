# Publication review

The 2026-11-11 publication review covers the remote `main` history and `v1.0.0` tag, tracked files, and GitHub Actions logs. Git author, committer and tagger email addresses were replaced with the repository owner's GitHub noreply address with explicit authorization. Commit IDs changed; original research commits and uncommitted work remain in the original local workspace.

Experimental results, source-file hashes, task identities and research conclusions are preserved. Historical source commit IDs and absolute paths in experimental manifests identify the original research inputs; they are provenance records, not promises that raw inputs are distributed or that the old Git IDs remain accessible. The README links to the rewritten scheduling-fix commit.

The public tree retains checkpoint/restore code, agent harness integration, budget controllers, formal comparison reports, compact evidence, and the selected historical `runs/formal-comparison-trace-v0.5/` manifest/configuration/analysis records. `.gitignore` excludes newly generated raw runs but does not remove those already tracked historical records. Raw trajectories, model/optimizer state, credentials and private cold-storage inventories stay local.

Dependency and benchmark provenance:

- mini-SWE-agent: <https://github.com/SWE-agent/mini-swe-agent> (MIT), installed as a dependency rather than vendored.
- Harbor: <https://github.com/laude-institute/harbor> (Apache-2.0), an external execution dependency.
- SWE-bench Pro: <https://github.com/scaleapi/SWE-bench_Pro-os>; task repositories and images remain subject to their upstream licenses and dataset terms. This release does not bundle task repository snapshots, model weights, or the complete benchmark dataset.

The review did not rerun cloud experiments or change experimental accounting. Local fixture tests validate code contracts; they do not constitute a new measured model result.
