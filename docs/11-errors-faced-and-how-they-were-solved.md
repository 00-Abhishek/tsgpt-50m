Interviewers often ask "What was the hardest problem?" These are real problems from this project, with causes and fixes.

| # | Problem | Cause | Fix / lesson |
| --- | --- | --- | --- |
| 1 | v0.2 synthetic model reached test perplexity 2.23, which looked excellent | Synthetic text was narrow and repetitive; the model memorised patterns | Low perplexity on easy data proves nothing. Moved to real, diverse text |
| 2 | v0.2 tokenizer reached only 1,387 of the 16,384 target vocabulary | Too little variety in 20,000 synthetic documents | Vocabulary size depends on data diversity; trained the final tokenizer on FineWeb-Edu |
| 3 | Controlled educational model: train ppl 2.95 but validation ppl 5,018 | Only 206k training tokens; model memorised them (severe overfitting) | Early stopping kept the step-25 checkpoint; concluded that scale was the bottleneck |
| 4 | Curated corpus too small (2.12M tokens after filtering) | Strict licensing, privacy and quality filters | Switched to FineWeb-Edu: already filtered for educational quality, 1B tokens |
| 5 | First content-screening run failed (attempt 1 report: status failed) | A tokenizer-related bug in the screening engine (pre-fix script kept as screening_engine_before_tokenizer_fix.py) | Fixed the tokenizer handling; kept the failed report and the pre-fix script for traceability |
| 6 | PowerShell wrote files with a UTF-8 BOM, breaking parsers | Windows PowerShell default encoding | Forced UTF-8 without BOM (commit: Fix PowerShell UTF-8 encoding without BOM) |
| 7 | Native Python packages blocked; a PDF extraction engine refused to run | Windows Application Control policy | Replaced the blocked PDF engine; documented the limitation in release notes |
| 8 | Alice in Wonderland 'held-out' text partly appeared in training (10/200 windows) | Public-domain text is all over the web | Built a separate clean holdout from recent library documentation; report both numbers |
| 9 | Training stopped at ~update 12,550 of 15,265 | Session interruption (no error in the log) | Resumed from step 12,500 with full optimizer and RNG state; verified restore |
| 10 | torch.compile not usable | No stable compile path on native Windows | Trained in eager mode; benchmarked to confirm throughput (~60k tokens/s) |
| 11 | Generated text loops and repeats | Small model; greedy-like sampling | Nucleus sampling (top-p 0.9), temperature 0.7–0.8, repetition penalty 1.15 |
| 12 | After SFT, answers are fluent but wrong | 50M parameters cannot store much knowledge | Documented as a limitation; next step is a larger model or more tokens |
| 13 | HellaSwag download returned HTTP 404 | The original GitHub file location no longer exists | Download from the Hugging Face copy (Rowan/hellaswag parquet) with GitHub as fallback; check that all 10,042 items arrived |
| 14 | Smoke test showed 38.5%, full run 28.17% | The first items are easier than average | Never report partial-benchmark numbers |
| 15 | Hybrid synthetic-data and 7M pilot plans could not start | No approved eligibility review for those sources | Kept the gates closed rather than bypassing them; used FineWeb-Edu instead |
