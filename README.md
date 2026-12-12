# TSGPT-50M — Transcript Generative Pre-trained Transformer

A GPT-style language model written and trained **from scratch** in PyTorch — tokenizer, transformer, training loop, checkpointing and evaluation — on a single 8 GB consumer GPU.

> **This repository contains project documentation only.** The training code, model weights and datasets are kept private. Code and weights are available on request.

## Background

The project began as *YouTubeGPT*: its first model (v0.1, 13.9M parameters) was trained on YouTube transcripts, which is where the TSGPT name comes from.

The current 50M model was trained on FineWeb-Edu educational web text, because the transcript corpus did not pass the project's own data-approval checks.

## Results

| Metric | Value |
| --- | --- |
| Parameters | 50,202,880 |
| Training data | 1.0B tokens of FineWeb-Edu (sample-10BT, pinned revision), one pass |
| Training time | ~4.6 h on an RTX 4060 Ti 8 GB (~60k tokens/s, 1.6 GB peak VRAM) |
| Validation perplexity | **27.46** (FineWeb-Edu held-out split) |
| Clean out-of-distribution perplexity | 47.36 (recent library documentation) |
| HellaSwag, zero-shot (10,042 items) | **28.17% acc_norm** · 27.28% acc · random = 25% |
| Instruction tuning | Alpaca-cleaned, 50.7k pairs, 3 epochs, response-only loss |

## Architecture

Pre-norm decoder-only transformer (GPT-2 style):

- 8 layers, 10 heads x 64, hidden 640, FFN 2,560, context 512
- Learned positional embeddings, GELU, weight-tied output head
- `scaled_dot_product_attention` with a causal mask
- Custom byte-level BPE tokenizer, 16,384-token vocabulary (token IDs stored as uint16)

## Training recipe

| Item | Setting |
| --- | --- |
| Batch | 4 x 512 tokens x 32 accumulation = 65,536 tokens/update, 15,265 updates |
| Optimizer | Fused AdamW, beta = (0.9, 0.95), weight decay 0.1 on 2-D weights only |
| Schedule | 500-step linear warmup, then cosine decay 6e-4 to 6e-5 |
| Precision | BF16 autocast, FP32 cross-entropy, TF32 matmuls |
| Stability | Gradient clipping at 1.0; exact resume (optimizer, RNG and sampler state) |
| Integrity | SHA-256 of tokenizer, dataset manifest and checkpoints verified on load |

## What was built from scratch

- A byte-level BPE tokenizer trained on the corpus (16,384-token vocabulary)
- The transformer itself: attention, blocks, config and forward pass
- The pretraining engine, including exact-resume checkpointing
- Instruction tuning on Alpaca-cleaned
- Evaluation: validation and out-of-distribution perplexity, plus a zero-shot HellaSwag benchmark
- A project handbook covering design decisions, errors faced, and interview notes

## Limitations

A 50M-parameter model trained on 1B tokens writes fluent English but drifts off topic and invents facts. Instruction tuning teaches the answer format, not knowledge.

This is a private, non-commercial academic project; the Alpaca data carries non-commercial terms.

## Author

**Abhishek Pal** — B.Tech Artificial Intelligence, Amity University Lucknow
