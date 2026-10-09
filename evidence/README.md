# Frozen Development Evidence

These files are minimized, immutable inputs for the frozen Adaptive comparison policy. They contain only completed continuation fields consumed by `SmoothedEmpiricalBudgetEstimator`; raw trajectories, patches, verifier logs, and local artifact paths remain excluded from Git.

The expected SHA-256 hashes and development-task allowlist are frozen in `configs/algorithm-comparison-suite.json`. Formal Adaptive runs reject a missing allowlist, missing hash, hash mismatch, or evidence row outside that allowlist.
