# TSGPT-50M — Project Handbook

Design decisions, results, errors faced and interview notes for the TSGPT-50M project.

## Introduction

TSGPT-50M

Transcript Generative Pre-trained Transformer: a GPT language model built and trained from scratch on a single 8 GB GPU

Complete project handbook: design, data, training, evaluation, errors faced, and interview preparation

| Author | Abhishek Pal, B.Tech Artificial Intelligence, Amity University Lucknow (2023–2027) |
| --- | --- |
| Former name | YouTubeGPT (project folder is still <project-root>) |
| Hardware | NVIDIA GeForce RTX 4060 Ti 8 GB, 32 GB RAM, Windows |
| Status | Pretraining, instruction tuning and benchmark complete (December 2026) |
| Headline result | 50.2M parameters · 1.0B training tokens · validation perplexity 27.5 · HellaSwag acc_norm 28.17% |

Every number in this document was taken from the project's own reports, configs and logs in <project-root> (file names are given where it matters), so you can defend each figure in an interview.

Contents

(If the contents list is empty, right-click it in Word and choose Update Field.)

## 1. Project at a glance

TSGPT-50M is a decoder-only transformer language model (the same family as GPT-2) that was written from scratch in PyTorch, initialised with random weights, and pretrained on one billion tokens of educational web text. It was then instruction-tuned on Alpaca and evaluated on a standard commonsense benchmark. Nothing was downloaded pre-trained: the tokenizer, model code, data pipeline, training loop, checkpointing and evaluation are all the project's own.

| Item | Value | Source |
| --- | --- | --- |
| Parameters | 50,202,880 | configs/natural/fineweb_edu_v1.json |
| Architecture | 8 layers · 10 heads · 640 hidden · 2,560 FFN · context 512 | model/v02/ |
| Tokenizer | Byte-level BPE, 16,384 tokens, trained on the corpus | tokenizer/natural/fineweb_edu_v1/ |
| Pretraining data | FineWeb-Edu (sample-10BT, pinned revision) | fineweb_edu_v1.json |
| Training tokens | 1,000,428,344 (one pass, 0.99998 epochs) | training_report.json |
| Optimizer updates | 15,265 × 65,536 tokens | training_report.json |
| Training time | 16,529 s ≈ 4.6 hours at ~60,000 tokens/s | training_report.json |
| Peak GPU memory | 1,637 MiB allocated (of 8 GB) | training_report.json |
| Validation perplexity | 27.46 (full validation set, final checkpoint) | final_evaluation.json |
| Clean held-out perplexity | 47.36 (text never seen in training) | final_evaluation.json |
| HellaSwag (zero-shot) | acc_norm 28.17% · acc 27.28% · random 25% | hellaswag_report_20261212_171422.json |
| Instruction tuning | Alpaca-cleaned, 50,725 pairs, 3 epochs, 453 updates, 9.8 minutes | logs/natural/alpaca_sft_v1/train.log |

## 2. About the name

TSGPT stands for Transcript Generative Pre-trained Transformer. The project began as YouTubeGPT, and its first model (v0.1, 13.9M parameters) was trained on YouTube transcripts: the v0.1 pipeline downloads the common-pile/youtube dataset into data/raw/youtube_transcripts.jsonl, preprocesses it and tokenises it for training. The name records where the project started.

Be ready for this question:  The final 50M model was not trained on transcripts; it was trained on FineWeb-Edu educational web text. Interviewers who read the name will ask "which transcripts?". Answer it directly: the name comes from the first version; the transcript corpus was not approved for the main run, so the final model moved to FineWeb-Edu (see Section 3).

Practical note:  Rename the GitHub repository and README to TSGPT, but keep the folder <project-root> as it is. Several scripts hard-code that path (for example ROOT = Path(r"<project-root>") in the experiment scripts), and checkpoint reports store absolute paths.

## 3. How the project evolved

The final model is the result of seven stages. Being able to tell this story, including the failures, is more convincing in an interview than the final number alone.

| Stage | What was built | Key result | What it taught |
| --- | --- | --- | --- |
| v0.1 | 13.9M-param GPT trained on YouTube transcripts, 8k BPE tokenizer, first training loop | Val loss 4.02, ppl 55.6 after 5,000 steps | End-to-end pipeline works |
| v0.2 (synthetic) | 50.2M architecture, BF16 engine, checkpoint recovery, data screening, MinHash dedup, Gradio app | Test ppl 2.23 on synthetic text; 40.6M params because vocab was only 1,387 | Very low perplexity on repetitive synthetic data means nothing |
| Educational corpus | Licensed textbooks, maths and technical docs; privacy filtering; toxicity screening with two models | 1,031 documents, 2.12M tokens retained from 1,203 | Careful curation produces far too little data |
| Controlled experiment | 3.45M-param model on the 206k-token curated set | Train ppl 2.95 vs validation ppl 5,018 (latest checkpoint) | Severe overfitting: data scale matters more than curation |
| TinyStories replication | 6.9M-param model, 100M tokens | Val ppl 8.14 in 11 minutes | Recipe validated at 100M-token scale |
| FineWeb-Edu v1 (main) | 50.2M model, 1.0B tokens, 4.6 h | Val ppl 27.46; clean holdout ppl 47.36 | The final pretrained model |
| Alpaca SFT + HellaSwag | Instruction tuning; standard benchmark | SFT val loss 2.307 → 2.246; HellaSwag 28.17% | Fluent but factually weak at 50M |

## 4. Technology stack

| Area | Tools | Used for |
| --- | --- | --- |
| Language & framework | Python 3.11, PyTorch 2.11 (CUDA 12.8) | Model, training, evaluation |
| Tokenizer | Hugging Face tokenizers 0.23 (byte-level BPE) | Training a custom 16k vocabulary |
| Data | Hugging Face datasets, huggingface_hub, NumPy memmap, pyarrow | Download, tokenise, store 1B tokens as uint16 |
| Deduplication | datasketch (MinHash LSH) | Removing near-duplicate documents |
| Content screening | unitary/toxic-bert, KoalaAI/Text-Moderation | Flagging unsafe text in the curated corpus |
| Monitoring | TensorBoard, JSON reports, stdout logs | Loss curves, throughput, memory |
| Interface | Gradio | Local text-generation demo (app_v02.py) |
| Engineering | Git (feature branches), PowerShell, SHA-256 hashing | Versioning, reproducibility, integrity checks |

## 5. Model architecture

The model is a GPT-2-style pre-norm decoder-only transformer. Each token is converted to a vector, passed through 8 identical blocks, and turned back into a probability distribution over the 16,384-token vocabulary.

tokens [B, T]

-> token embedding (16384 x 640) + position embedding (512 x 640)

-> 8 x TransformerBlock:

x = x + Attention(LayerNorm(x))   # causal, 10 heads x 64 dims

x = x + MLP(LayerNorm(x))         # 640 -> 2560 -> 640, GELU

-> final LayerNorm

-> lm_head (tied to token embedding) -> logits [B, T, 16384]

### 5.1 Configuration

| Setting | Value | Why |
| --- | --- | --- |
| n_layer | 8 | Depth that fits the compute budget |
| n_head / head_dim | 10 / 64 | 64-dim heads are the standard GPT-2 choice |
| n_embd | 640 | Hidden size; must divide evenly by 10 heads |
| FFN size | 2,560 (4 × 640) | Standard 4× expansion |
| block_size (context) | 512 tokens | Enough for paragraphs; attention cost grows with T² |
| vocab_size | 16,384 | Small vocab keeps the embedding table affordable and fits in uint16 |
| dropout | 0.0 | Single pass over 1B tokens: little risk of overfitting |
| bias | true | GPT-2 convention |
| Weight tying | lm_head = token embedding | Saves 10.5M parameters |
| Attention kernel | F.scaled_dot_product_attention(is_causal=True) | Uses PyTorch's fused/flash attention path |

### 5.2 Where the 50,202,880 parameters are

| Component | Calculation | Parameters |
| --- | --- | --- |
| Token embedding (shared with output) | 16,384 × 640 | 10,485,760 |
| Position embedding | 512 × 640 | 327,680 |
| Attention per layer | 640×1920 + 1920 (QKV) + 640×640 + 640 (proj) | 1,640,960 |
| MLP per layer | 640×2560 + 2560 + 2560×640 + 640 | 3,280,000 |
| LayerNorms per layer | 2 × (640 + 640) | 2,560 |
| 8 layers | 8 × 4,923,520 | 39,388,160 |
| Final LayerNorm | 640 + 640 | 1,280 |
| Total |  | 50,202,880 |

This hand calculation matches the parameter count printed by the training script exactly, which is a good check to mention in an interview.

### 5.3 Initialisation

All Linear and Embedding weights: normal distribution, mean 0, std 0.02; biases zero.

Residual output projections (c_proj): std 0.02 / √(2 × n_layer). This keeps the residual stream from growing as layers are stacked (GPT-2 trick).

## 6. Data pipeline

### 6.1 Pretraining corpus: FineWeb-Edu

| Property | Value |
| --- | --- |
| Dataset | HuggingFaceFW/fineweb-edu, config sample-10BT |
| Pinned revision | 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 (so the data can be reproduced exactly) |
| Train / validation split | Deterministic: int(SHA256(doc_id), 16) % 1000 == 0 → validation, else train (≈0.1% validation) |
| Training tokens | 1,000,428,344 |
| Validation tokens | 976,300 |
| Token budget | Target 1.0B tokens, one pass (max_token_passes = 1); fallback plan 600M |
| Storage | Tokens saved as uint16 binary files and read with NumPy memmap (vocab < 65,536) |
| Integrity | SHA-256 of tokenizer, dataset manifest and binaries checked before training and inside every checkpoint |

Why split by a hash of the document ID? Splitting by document (not by token position) guarantees that no document is partly in training and partly in validation, and hashing makes the split identical on every run without storing a list.

### 6.2 Tokenizer

Byte-level BPE trained on the corpus itself with vocabulary 16,384 and min_frequency 2.

Special tokens: <pad>, <unk>, <bos>, <eos>, <|endoftext|>.

Byte-level means any UTF-8 text can be encoded; nothing becomes an unknown token.

16,384 < 65,536, so every token ID fits in 2 bytes (uint16), which halves disk and RAM use compared with int32.

### 6.3 Earlier curated corpus (kept for the story)

Before FineWeb-Edu, a hand-curated educational corpus was built from licensed textbooks, mathematics material and technical documentation. The pipeline was thorough but showed that careful curation alone cannot reach the scale a language model needs.

| Step | Result |
| --- | --- |
| Input | 1,203 documents, 2.36M tokens (textbooks, mathematics, technical) |
| Privacy filtering | 145 documents quarantined |
| Quality filtering | 26 documents rejected |
| Near-duplicate removal | MinHash LSH (128 permutations, 5-word shingles, Jaccard ≥ 0.85): 1 duplicate |
| Retained | 1,031 documents, 2.12M tokens |
| Toxicity screening | unitary/toxic-bert and KoalaAI/Text-Moderation over every document (40k and 17k tokens/s) |
| Licensing policy | Sources with unknown or conflicting rights excluded; private, non-commercial academic use only |

## 7. Training

### 7.1 Training configuration

| Setting | Value | Explanation |
| --- | --- | --- |
| Micro-batch | 4 sequences × 512 tokens | What fits in one forward/backward pass |
| Gradient accumulation | 32 micro-batches | Gradients summed before each optimizer step |
| Tokens per update | 4 × 512 × 32 = 65,536 | Effective batch size |
| Total updates | 15,265 | 1.0B tokens ÷ 65,536 |
| Optimizer | AdamW (fused), β1 0.9, β2 0.95 | β2 0.95 is the usual LLM setting for stability |
| Weight decay | 0.1 on 2-D weights only | Biases and LayerNorm parameters are not decayed |
| Learning rate | Peak 6e-4, minimum 6e-5 | Cosine decay to 10% of peak |
| Warmup | 500 updates (linear) | Avoids unstable early updates |
| Gradient clipping | Global norm 1.0 | Prevents loss spikes |
| Precision | BF16 autocast; FP32 cross-entropy; TF32 matmuls | Faster and lighter; BF16 needs no loss scaling |
| torch.compile | Off | No proven stability on native Windows |
| Evaluation | Every 500 updates; human-text check every 2,000 |  |
| Checkpoints | latest every 1,000; best on validation improvement; step_N snapshots | Atomic save: write .tmp then rename |
| Seed | 42 | Reproducibility |

### 7.2 Choosing the batch size: GPU benchmark

Before the real run, every micro-batch size was benchmarked on the 50.2M model at context 512 (reports/v02/gpu_benchmark.json):

| Micro-batch | Tokens/s | Peak memory | Result |
| --- | --- | --- | --- |
| 2 | 56,850 | 1,279 MiB | OK |
| 4 | 67,479 | 1,644 MiB | OK (used for the FineWeb run) |
| 8 | 72,815 | 2,399 MiB | OK, fastest; recommended by the benchmark |
| 16 | 70,405 | 3,908 MiB | OK, slower than 8 |
| 32 | — | — | Stopped by the memory-safety limit |

The real run measured about 59,000–66,000 tokens/s, with peak memory of 1.64 GB. The model fits easily in 8 GB; the limit is compute time, not memory.

### 7.3 Learning-rate schedule

if step <= 500:                      # linear warmup

lr = 6e-4 * step / 500

else:                                # cosine decay to 6e-5

p  = (step - 500) / (15265 - 500)

lr = 6e-5 + 0.5 * (1 + cos(pi * p)) * (6e-4 - 6e-5)

### 7.4 Loss curve

Loss starts at 9.86, close to ln(16,384) = 9.70, which is exactly what a randomly initialised model should give (it is guessing uniformly). It falls fast in the first 1,000 updates, then slowly. Train and validation stay close the whole way, so the model is not overfitting; it is limited by size and data.

| Update | Train loss | Validation loss | Validation ppl |
| --- | --- | --- | --- |
| 0 | 9.858 | 9.861 | ≈19,000 |
| 500 | 5.196 | 5.166 | 175.1 |
| 1,000 | 4.278 | 4.314 | 74.7 |
| 2,000 | 3.860 | 3.935 | 51.2 |
| 5,000 | 3.530 | 3.614 | 37.1 |
| 10,000 | 3.328 | 3.417 | 30.5 |
| 15,265 (final) | 3.232 | 3.325 | 27.8 |

### 7.5 Interruption and exact resume

The first long run stopped at about update 12,550 (the log ends without an error). Training was resumed from the step-12,500 checkpoint. The resume restored the model weights, AdamW optimizer moments, the Python / NumPy / Torch / CUDA random-number states and the data-sampler state, and verified that the configuration was unchanged ("RESTORE VERIFIED" in logs/natural/fineweb_edu_v1/resume_12500.stdout.log). The resumed run behaved exactly as an uninterrupted run would, and finished at update 15,265.

## 8. Evaluation and results

### 8.1 Perplexity on three kinds of text

| Evaluation set | Loss | Perplexity | What it tells you |
| --- | --- | --- | --- |
| FineWeb-Edu validation (976,299 targets) | 3.313 | 27.46 | In-distribution quality |
| Alice in Wonderland (40,891 targets) | 3.483 | 32.57 | Older literary English; 10 of 200 sampled windows also appeared in training, so not a clean test |
| Clean holdout (42,595 targets) | 3.858 | 47.36 | Recent documentation text kept out of training: the honest generalisation number |

The clean holdout came from four documentation sources (labelled python314, pandas30, scipy116 and python315 in the report). The hardest was scipy116 (perplexity 65.9), which is dense technical writing.

Perplexity = e^(loss). A perplexity of 27.5 means that, on average, the model is as uncertain as if it were choosing among about 27 equally likely next tokens, compared with 16,384 for a random guess.

### 8.2 HellaSwag benchmark

HellaSwag is a commonsense sentence-completion benchmark: each item gives a context and four possible endings, and the model must choose the most plausible one. Random guessing scores 25%.

| Metric | TSGPT-50M | Random | GPT-2 small (124M, for reference) |
| --- | --- | --- | --- |
| acc_norm (headline) | 28.17% | 25.00% | ≈31% |
| acc | 27.28% | 25.00% | ≈29% |
| Items | 10,042 (full validation set) |  |  |
| Run time | 49 seconds on the RTX 4060 Ti |  |  |

Method (eval_hellaswag.py): for each ending, compute the sum of log-probabilities of the ending tokens given the context. acc picks the highest sum; acc_norm divides by the ending's length in bytes first, so long endings are not penalised for having more tokens. Text clean-up follows lm-evaluation-harness.

Check of the script: the batched, padded scoring was verified against a one-sequence-at-a-time reference (difference below 0.00001), and a random model scored about 25%, as it should.

Interpretation: +3.2 points above chance, about half the gap to GPT-2 small, with roughly 40% of its parameters and far less training data.

Do not quote:  The 200-item smoke test gave 38.5%. The validation file starts with easier items, so a partial run overstates accuracy. Only the full 10,042-item result counts.

### 8.3 What the generated text looks like

Prompt: "The water in the shallow dish slowly disappeared because"

Output (excerpt): "…of its internal recharge. Bangladesh is currently among the countries that have been showing signs of declining water quality…"

The text is grammatical and on a related topic, but it drifts away from the question, invents facts and sometimes repeats itself. That is normal for a 50M base model: it has learned the form of English much better than facts or reasoning.

## 9. Instruction tuning (Alpaca SFT)

| Setting | Value |
| --- | --- |
| Dataset | yahma/alpaca-cleaned (pinned revision and SHA-256), private non-commercial research use |
| Pairs | 50,725 train / 1,015 validation (split by hash of the instruction, before packing) |
| Tokens | 9,883,273 train, of which 8,045,665 are response tokens |
| Prompt format | ### Instruction:\n{instruction + input}\n\n### Response:\n{response}<\|endoftext\|> |
| Loss masking | Prompt tokens labelled -100 (ignored); loss only on response tokens |
| Starting point | FineWeb-Edu checkpoint at update 15,265 |
| Schedule | 3 epochs, 453 updates, 128 windows of 512 tokens per update, peak LR 4e-5 → 4e-6, 20 warmup |
| Time | 587.5 seconds |
| Validation loss | 2.307 (epoch 1) → 2.287 → 2.258 → 2.249 → 2.246 (final) |
| Sampling | temperature 0.7, top-p 0.9, repetition penalty 1.15 |

Result: the model learned the instruction-following *format* (it answers in the right shape, uses numbered lists, writes emails) but not the *content*. Example: asked "If three notebooks cost six dollars in total, what does one notebook cost?", it wrote a paragraph about pricing instead of "2 dollars". The lesson: SFT teaches style, not knowledge; knowledge must come from pretraining scale.

Why the learning rate is 15× lower than pretraining (4e-5 vs 6e-4): a large learning rate would overwrite what pretraining learned (catastrophic forgetting). Fine-tuning only needs small adjustments.

## 10. Engineering practices

Reproducibility: fixed seed 42; pinned dataset revisions; deterministic hash-based splits; every config and report saved as JSON.

Integrity checks: each checkpoint stores the SHA-256 of the tokenizer and dataset manifest; loading refuses to continue on any mismatch, so a model can never be evaluated with the wrong tokenizer.

Exact resume: optimizer state, all random-number states and the sampler state are saved, and a restore check runs before training continues.

Safe writes: checkpoints are written to a .tmp file and renamed (atomic); historical step snapshots and evaluation reports refuse to overwrite existing files.

Isolated experiments: every experiment has its own config, checkpoint, report and log folders, so runs never overwrite each other.

Honest reporting: reports carry flags such as synthetic, test_set_used: false, production_ready: false, and record contamination (the Alice 10/200 overlap) instead of hiding it.

Governance: a written policy for private, non-commercial academic use; sources with unknown licences are excluded; no automatic data approval.

Version control: Git with feature branches (development/v0.2, development/natural-language, development/phase4) and descriptive commits.

## 11. Errors faced and how they were solved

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

## 12. Interview questions and answers

### 12.1 Project overview

Q. Tell me about this project in one minute.

I built a GPT-style language model from scratch in PyTorch: my own tokenizer, model code, training loop and evaluation. I pretrained a 50-million-parameter model on one billion tokens of educational web text on a single 8 GB RTX 4060 Ti in about 4.6 hours, reaching validation perplexity 27.5. I then instruction-tuned it on Alpaca and benchmarked it on HellaSwag, where it scores 28.2% against a 25% random baseline. Along the way I learned why data scale matters: an earlier hand-curated corpus of 2 million tokens overfitted badly, which is why I moved to FineWeb-Edu.

Q. Why is it called TSGPT if the final model was not trained on transcripts?

The project started as a model for YouTube transcripts, and the first version used transcript data. For the main 50M run I needed a large corpus with clear licensing and quality, and the transcript data had not passed my own approval checks, so I switched to FineWeb-Edu. I kept the name because it tells the project's history, and I state the actual training data everywhere I report results.

Q. Why build from scratch instead of fine-tuning an existing model?

To understand every part of the pipeline: tokenisation, attention, initialisation, mixed precision, learning-rate schedules, checkpointing and evaluation. Fine-tuning hides most of these. The trade-off is that a from-scratch 50M model is much weaker than fine-tuning a pretrained model, and I say that openly.

Q. What is the most important thing you learned?

That data quantity and quality decide the outcome more than model code. My curated 206k-token experiment reached train perplexity 2.95 but validation perplexity 5,018: pure memorisation. With 1B tokens, train and validation loss stayed within 0.1 of each other.

Q. Is the model useful?

Not as a product. It writes fluent English but makes up facts. Its value is as a fully understood, reproducible baseline and as evidence that I can run a complete LLM training pipeline.

### 12.2 Architecture and transformers

Q. Why decoder-only?

For next-token generation, a decoder-only model is the simplest: one stack with causal (masked) self-attention, trained with one objective, predicting the next token. Encoder-decoder models are designed for input-to-output tasks like translation.

Q. What does causal self-attention do?

Each position builds its output as a weighted average of value vectors from itself and earlier positions. Weights come from softmax(QKᵀ/√d). The causal mask blocks attention to future tokens, so the model cannot cheat during training.

Q. Why divide by √d in attention?

Dot products of d-dimensional vectors grow with d. Without scaling, softmax saturates, gradients vanish and training stalls. Dividing by √64 = 8 keeps the scores in a reasonable range.

Q. Why multiple heads?

Each head can attend to a different kind of relationship (nearby words, the subject of a sentence, matching brackets). 10 heads of 64 dimensions cost the same as one 640-dimension head but give more variety.

Q. Pre-norm vs post-norm?

I use pre-norm: LayerNorm before attention and MLP, inside the residual branch. It gives a clean residual path from input to output and trains more stably, especially without careful warmup. GPT-2 and most modern LLMs use pre-norm.

Q. What is weight tying?

The output projection reuses the token-embedding matrix. It saves 10.5M parameters (about 21% of the model) and usually improves quality, because the same vector represents a token on input and output.

Q. Why learned position embeddings and not RoPE?

Learned embeddings are the GPT-2 design and are simple to implement and verify. RoPE generalises better to longer contexts and is used in modern models (LLaMA); it is a sensible upgrade for the next version.

Q. How did you calculate 50,202,880 parameters?

Token embedding 16,384×640 = 10.49M, position 512×640 = 0.33M, each block 4.92M (attention 1.64M, MLP 3.28M, LayerNorms 2,560) × 8 = 39.39M, final LayerNorm 1,280. The total matches the script's count exactly.

### 12.3 Tokenizer

Q. What is BPE?

Byte Pair Encoding starts from single bytes and repeatedly merges the most frequent adjacent pair into a new token until the vocabulary is full. Common words become single tokens; rare words split into pieces, so nothing is out-of-vocabulary.

Q. Why a 16k vocabulary instead of GPT-2's 50k?

In a 50M model, a 50k vocabulary would put about 32M parameters in the embedding table alone. 16k keeps it at 10.5M, leaving more capacity for transformer layers, and IDs fit in uint16. The cost is slightly longer token sequences.

Q. Why train your own tokenizer?

So it matches the corpus statistics, and so the whole pipeline is my own. Every checkpoint stores the tokenizer's SHA-256, so a model can never be used with the wrong tokenizer.

### 12.4 Training

Q. How did a 50M model fit in 8 GB?

It used only 1.64 GB. Weights, gradients and AdamW states for 50M parameters are roughly 0.8 GB; BF16 autocast halves activation memory; a micro-batch of 4 keeps activations small; gradient accumulation (×32) still gives an effective batch of 65,536 tokens. The real constraint was compute time.

Q. What is gradient accumulation?

Run several small forward/backward passes and add up their gradients before one optimizer step. It simulates a large batch on a small GPU.

Q. Why BF16 and not FP16?

BF16 has the same exponent range as FP32, so it does not overflow or underflow the way FP16 can, and it needs no loss scaling. Ada GPUs like the 4060 Ti support it natively. Cross-entropy is still computed in FP32 for accuracy.

Q. Why warmup and cosine decay?

At the start, Adam's moment estimates are unreliable and a full learning rate can make loss spike or diverge, so it ramps up over 500 updates. Cosine decay then lowers the rate smoothly so the model settles into a good minimum.

Q. Why AdamW with β2 = 0.95?

AdamW applies weight decay separately from the gradient update, which works better than L2 inside Adam. β2 = 0.95 makes the second-moment estimate react faster, which reduces instability in large-batch transformer training.

Q. Why not apply weight decay to biases and LayerNorm?

They are 1-D scale and shift parameters. Pushing them toward zero does not regularise anything useful and can hurt training.

Q. What does gradient clipping do?

If the overall gradient norm exceeds 1.0, all gradients are scaled down. One bad batch then cannot cause a huge destructive update.

Q. How do you know the model is not overfitting?

Train loss 3.232 and validation loss 3.325 at the end are close, and validation loss fell at every evaluation. The data was seen only once (0.99998 epochs), so memorisation is unlikely.

Q. What happened when training was interrupted?

It stopped near update 12,550. I resumed from the 12,500 checkpoint, restoring weights, optimizer moments, all random-number states and the data-sampler state, and a verification step confirmed the configuration was unchanged before training continued.

Q. How long did it take, and how fast was it?

About 16,500 seconds (4.6 hours) at roughly 60,000 tokens per second.

### 12.5 Evaluation

Q. What is perplexity?

The exponential of the average cross-entropy loss. It is the effective number of tokens the model is choosing between at each step: 27.5 for this model versus 16,384 for a random guess.

Q. Why is the clean-holdout perplexity (47.4) higher than validation (27.5)?

Validation comes from the same distribution as training (FineWeb-Edu). The clean holdout is technical documentation written after the data snapshot: a different style and never seen. The gap measures how well the model generalises outside its training distribution.

Q. What is HellaSwag and how is it scored?

4-way commonsense sentence completion. For each ending I sum the log-probabilities of its tokens given the context and pick the highest. acc_norm divides by ending length in bytes so longer endings are not unfairly penalised. Random chance is 25%; my model gets 28.17%.

Q. Why only 28%?

Benchmark accuracy grows with parameters and training tokens. GPT-2 small, with 124M parameters and much more data, gets about 31%. My result is in line with that scaling.

Q. What is data contamination and did you check for it?

Contamination means test text also appears in training, which inflates scores. I found that 10 of 200 sampled windows of my Alice in Wonderland test set matched training data, so I reported it as contaminated and built a separate clean holdout.

### 12.6 Instruction tuning

Q. Pretraining vs SFT?

Pretraining teaches language and knowledge by predicting the next token on raw text (1B tokens here). Supervised fine-tuning teaches a format, following instructions, from about 10M tokens of prompt-response pairs, starting from the pretrained weights.

Q. Why mask the prompt tokens?

The model should learn to produce answers, not to predict the user's question. Prompt positions get label -100, so cross-entropy ignores them; 8.0M of the 9.9M training tokens contributed to the loss.

Q. Why are the SFT answers still wrong?

SFT changes behaviour, not knowledge. A 50M model trained on 1B tokens holds very little factual knowledge, so it produces well-formatted answers with wrong content.

### 12.7 Engineering and judgement

Q. How did you make the results reproducible?

Pinned dataset revisions, deterministic hash splits, a fixed seed, SHA-256 checks on tokenizer, data and checkpoints, and every config and result saved as JSON.

Q. What would you do with more compute?

Train a ~124M model on 2.5B+ tokens, switch to RoPE and a 32k vocabulary, add more benchmarks (ARC-Easy, PIQA, LAMBADA), and try torch.compile on Linux for speed.

Q. What would you do differently?

Start with a large public corpus such as FineWeb-Edu from day one, and benchmark earlier. I spent a long time curating a small corpus before learning that 2M tokens cannot train a 50M model.

### 12.8 Behavioural questions using this project

Q. Tell me about a failure.

My carefully curated educational corpus produced a model with train perplexity 2.95 but validation perplexity 5,018. I had optimised for data cleanliness and ignored scale. I analysed the gap, recognised overfitting, ran a TinyStories replication to validate the recipe at 100M tokens, and then moved to FineWeb-Edu at 1B tokens, where train and validation loss stayed close.

Q. Tell me about a time you found a problem in your own results.

My first HellaSwag smoke test gave 38.5% on 200 items. Before reporting it I ran all 10,042 items and got 28.17%, because the first items are easier. I also found my Alice test set was partly contaminated. In both cases I reported the honest number.

Q. How do you handle setbacks?

When training stopped at update 12,550 after hours of work, I did not restart from zero. Because I had built full-state checkpointing earlier, I resumed from 12,500 and verified that the restored state matched.

## 13. Limitations and future work

| Limitation | Next step |
| --- | --- |
| Small model (50M) and data (1B tokens) | ~124M parameters on 2.5B+ tokens |
| Facts and reasoning are weak; outputs drift | Scale up; retrieval augmentation (RAG) for factual answers |
| Context only 512 tokens; learned positions | RoPE positional encoding; 1,024–2,048 context |
| Only one standard benchmark | Add ARC-Easy, PIQA, LAMBADA, WinoGrande |
| Eager mode on Windows | torch.compile or FlashAttention on Linux/WSL |
| Private, non-commercial data terms (Alpaca) | Separate licence review before any public release |

## 14. Ready-to-use material

### 14.1 Resume entry

TSGPT-50M: GPT Language Model from Scratch | PyTorch, CUDA, Hugging Face Tokenizers

Pretrained a 50M-parameter decoder-only transformer from random initialisation on 1B FineWeb-Edu tokens on a single 8 GB GPU (RTX 4060 Ti) using BF16 mixed precision and gradient accumulation

Reached validation perplexity 27.5 and 28.2% zero-shot HellaSwag accuracy (random baseline 25%), evaluated with lm-evaluation-harness-style scoring

Instruction-tuned on 50.7k Alpaca pairs with response-only loss; built a custom 16k BPE tokenizer and a hash-verified, exactly resumable checkpoint and data pipeline

### 14.2 Thirty-second spoken pitch

"I built a GPT model from scratch: tokenizer, transformer, training loop and evaluation, all in PyTorch. I trained a 50-million-parameter version on a billion tokens on my own 8 GB GPU in under five hours. It reaches perplexity 27.5 and beats random on the HellaSwag benchmark. The biggest lesson was that data scale matters more than clever code: my first, hand-curated dataset was too small and the model just memorised it."

### 14.3 Commands

cd <project-root>

.\.venv\Scripts\activate

python sample.py "The water cycle is"   # generate text on CPU

python eval_hellaswag.py --limit 200     # quick smoke test

python eval_hellaswag.py                 # full HellaSwag (~1 min)

python app_v02.py                        # Gradio demo (v0.2 model)

## 15. Glossary

| Term | Meaning |
| --- | --- |
| Token | A piece of text (word, part of a word or byte) that the model reads and predicts |
| Cross-entropy loss | How surprised the model is by the correct next token; lower is better |
| Perplexity | e^loss; the effective number of choices per token |
| Epoch / pass | One full sweep over the training data |
| Optimizer update / step | One weight update; here 65,536 tokens each |
| Gradient accumulation | Summing gradients over several micro-batches before an update |
| BF16 | 16-bit brain floating point: FP32's range with less precision |
| Warmup | Gradually increasing the learning rate at the start |
| Cosine decay | Lowering the learning rate along a cosine curve |
| Weight tying | Sharing the input embedding and output projection matrix |
| SFT | Supervised fine-tuning on prompt-response pairs |
| Zero-shot | Evaluated without being shown any examples of the task |
| acc_norm | Accuracy after normalising each option's log-probability by its length |
| Contamination | Test data that also appears in training data |
| MinHash LSH | Fast approximate method for finding near-duplicate documents |

## 16. Project folder map

| Path (inside <project-root>) | Contents |
| --- | --- |
| model\v02\ | GPT, TransformerBlock, CausalSelfAttention, GPTConfig |
| configs\natural\fineweb_edu_v1.json | Main pretraining configuration |
| scripts\natural\experiment\train_experiment.py | Pretraining engine (BF16, accumulation, cosine LR, exact resume) |
| scripts\natural\experiment\train_instruction_v1.py | Alpaca SFT |
| tokenizer\natural\fineweb_edu_v1\tokenizer.json | 16k byte-level BPE tokenizer |
| checkpoints\natural\fineweb_edu_v1\ | best.pt, latest.pt, step_12000/12500/15000/15265.pt |
| checkpoints\natural\alpaca_sft_v1\ | Instruction-tuned model and samples.json |
| reports\natural\fineweb_edu_v1\ | training_report, final_evaluation, final_samples, HellaSwag report |
| reports\natural\holdout_clean_v1\ | Clean held-out evaluation |
| logs\natural\ | stdout logs and TensorBoard event files |
| sample.py, eval_hellaswag.py, app_v02.py | Generation, benchmark, Gradio demo |
