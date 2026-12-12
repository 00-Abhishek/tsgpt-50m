Reproducibility: fixed seed 42; pinned dataset revisions; deterministic hash-based splits; every config and report saved as JSON.

Integrity checks: each checkpoint stores the SHA-256 of the tokenizer and dataset manifest; loading refuses to continue on any mismatch, so a model can never be evaluated with the wrong tokenizer.

Exact resume: optimizer state, all random-number states and the sampler state are saved, and a restore check runs before training continues.

Safe writes: checkpoints are written to a .tmp file and renamed (atomic); historical step snapshots and evaluation reports refuse to overwrite existing files.

Isolated experiments: every experiment has its own config, checkpoint, report and log folders, so runs never overwrite each other.

Honest reporting: reports carry flags such as synthetic, test_set_used: false, production_ready: false, and record contamination (the Alice 10/200 overlap) instead of hiding it.

Governance: a written policy for private, non-commercial academic use; sources with unknown licences are excluded; no automatic data approval.

Version control: Git with feature branches (development/v0.2, development/natural-language, development/phase4) and descriptive commits.
