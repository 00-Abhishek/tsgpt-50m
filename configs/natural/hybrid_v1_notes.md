# Hybrid v1 implementation boundaries — 2026-11-30

The owner accepted synthetic authorship up to 20% of final training tokens, with provisional 50/30/20 proportions. `hybrid_v1.json` implements that policy separately; previous configurations remain unchanged. No screening-policy amendment was accepted or implemented.

`<project-root>\scripts\phase4\hybrid_experiment.py --stage plan` reuses the existing approval gate and source-group splitter, then creates at most 100 generation requests with 1,024 output tokens each. This is at most 102,400 teacher-output tokens, not student-BPE tokens. It creates no approved synthetic records. The request plan preserves source hashes, reference spans, human-only held-out membership and teacher revision. It refuses an existing output directory. The local teacher executor and mixed-corpus training adapter are not yet connected; no end-to-end generation or training is claimed.

The tested `validate_mix` helper counts actual tokenizer tokens including BOS/EOS, rejects synthetic evaluation documents, reference/group leakage, unknown authorship, missing provenance, duplicates and unapproved records. It must accompany the existing hash-bound approval gate before future mixed-corpus export; it does not authenticate a reviewer by itself.

## Source decisions

Prefer existing eligible sources. For a narrow programming reference pilot, Python documentation has clearer direct licensing than a broad website collection: [PSF documentation terms](https://docs.python.org/3/license.html). Pin the edition, retain notices and check exceptions; no suitability approval follows from that license.

Programming Historian adds inspectable [external peer review](https://programminghistorian.org/en/reviewer-guidelines) and [CC BY terms](https://programminghistorian.org/en/about). Its non-specialist scholarly audience and workflow review do not certify our intended learner suitability. Specific lesson review histories can reduce duplicated educational-quality work, subject to reviewer acceptance of their scope.

Google ML Crash Course is secondary: [page-level reuse terms](https://developers.google.com/terms/site-policies) require notice and exception checks. General service terms and robots rules must also be checked for the actual access route. Generated page summaries must not be treated as human-authored prose. No acquisition was enabled.

## Teacher decision

Qwen3-4B-Instruct-2507 has an explicit [Apache-2.0 license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/LICENSE); SmolLM3-3B declares Apache-2.0 in its [model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B). Preserve notices and any conversion provenance. Neither license certifies generated facts, privacy, or output rights.

Ollama is already installed. Local `qwen3:4b`, ID prefix 359d7dd4bcda, is 2.5GB/Q4_K_M and includes an Apache license. This matches the [published Ollama tag metadata](https://ollama.com/library/qwen3:4b), but does not establish identity with Instruct-2507. Do not silently substitute it. No weights downloaded, no generation executed, no memory-fit or quality benchmark claimed. A 4-bit teacher with modest context is a candidate for the existing 8GB GPU, not a proven configuration.

## Practical calibration alternatives — investigated, not enabled

1. Narrow the initial subject/source scope, use published editorial evidence for the properties it actually covers, and commission review of the remaining suitability and rights gaps. This reduces scope without pretending that curation proves safety.
2. Prioritize disagreements, uncertain scores and privacy flags for expert adjudication; retain a separate representative validation sample. Preserve the existing 210/90 assignments and duplicate-group exclusions. Selected difficult cases alone cannot estimate population error. Synthetic data needs distribution-specific validation; old labels do not automatically transfer.
3. Active risk-control methods can reduce label cost, but still need authentic labels and assumptions: [NeurIPS 2024 active risk control](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6eb05d8bc6bd7bb6868c64b5802125bd-Abstract-Conference.html). Neither conformal methods nor agreement between models creates ground truth. [NIST](https://airc.nist.gov/airmf-resources/airmf/3-sec-characteristics/) likewise calls for representative evaluation and external validity.

A fully reviewed small corpus could support a proposed document-by-document approval route with automated screeners used only for triage. That would require a separately accepted screening-policy change; the current `thresholds_calibrated` gate remains intact. No reviewed corpus or qualified reviewer is currently available, so this is not an immediate workaround.

External assistance still needed: qualified suitability adjudication, authentic calibration/validation labels, and unresolved licensing exceptions. Authorship-policy acceptance supplies none of these. The live reference gate currently fails because `eligibility_approval.json` is absent. All 49.71M candidate tokens remain candidates, not approved references.
