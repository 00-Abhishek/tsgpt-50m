# YouTubeGPT v0.2.0-synthetic

## Release overview

YouTubeGPT v0.2.0-synthetic is an experimental decoder-only language model trained from random initialization using a custom PyTorch transformer implementation.

The release validates the end-to-end language model engineering pipeline. It is not a production-ready conversational assistant.

## Architecture

| Specification | Value |
|---|---:|
| Parameters | 40,604,800 |
| Transformer layers | 8 |
| Attention heads | 10 |
| Embedding dimension | 640 |
| Head dimension | 64 |
| Feed-forward dimension | 2,560 |
| Context length | 512 |
| Vocabulary size | 1,387 |
| Tokenizer | Byte-level BPE |
| Position embeddings | Learned |
| Weight tying | Enabled |

## Training

- Training dataset: 20,000 synthetic educational documents
- Training tokens: 2,020,186
- Optimizer: Fused AdamW
- Precision: BF16 mixed precision
- Micro-batch size: 8
- Gradient accumulation: 8
- Effective batch size: 64
- Optimizer updates: 300
- Total token exposures: 9,830,400
- Hardware: NVIDIA GeForce RTX 4060 Ti 8GB
- Combined training compute time: 103.96 seconds

## Evaluation

| Metric | Result |
|---|---:|
| Initial validation loss | 7.303129 |
| Final validation loss | 0.806112 |
| Validation perplexity | 2.239185 |
| Test loss | 0.803344 |
| Test perplexity | 2.232995 |
| Evaluated test targets | 203,210 |
| Evaluation throughput | 244,808 tokens/sec |
| Greedy generation throughput | 125.35 tokens/sec |

## Implemented features

- Dataset acquisition and quality analysis
- Experimental automated content-screening infrastructure
- Synthetic near-duplicate detection and channel-disjoint splitting prototypes
- Byte-level BPE tokenizer
- Memory-mapped binary token datasets
- Custom causal transformer architecture
- Gradient accumulation and cosine learning-rate scheduling
- Checkpoint saving and recovery
- TensorBoard monitoring
- Full test-set evaluation
- Temperature, top-k and top-p sampling
- Local Gradio inference interface

## Known limitations

The model was trained exclusively on synthetic educational text. Its low perplexity reflects performance on a narrow, repetitive distribution and does not establish general language understanding.

The model is not instruction-tuned and does not reliably answer questions or maintain conversations.

The acquired YouTube transcript corpus has not been approved for production training. The intended 50.2-million-parameter architecture has passed functional and GPU performance tests but has not undergone production pretraining.

Recurring Windows Application Control errors may affect native Python dependencies.

## Future development

- Approved natural-language corpus preparation
- Production tokenizer training
- 50.2-million-parameter model pretraining
- Language capability evaluation
- Conversational instruction fine-tuning
- Improved inference efficiency

## Release classification

Experimental synthetic research prototype. Local execution only.
