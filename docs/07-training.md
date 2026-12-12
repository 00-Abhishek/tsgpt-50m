## 7.1 Training configuration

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

## 7.2 Choosing the batch size: GPU benchmark

Before the real run, every micro-batch size was benchmarked on the 50.2M model at context 512 (reports/v02/gpu_benchmark.json):

| Micro-batch | Tokens/s | Peak memory | Result |
| --- | --- | --- | --- |
| 2 | 56,850 | 1,279 MiB | OK |
| 4 | 67,479 | 1,644 MiB | OK (used for the FineWeb run) |
| 8 | 72,815 | 2,399 MiB | OK, fastest; recommended by the benchmark |
| 16 | 70,405 | 3,908 MiB | OK, slower than 8 |
| 32 | — | — | Stopped by the memory-safety limit |

The real run measured about 59,000–66,000 tokens/s, with peak memory of 1.64 GB. The model fits easily in 8 GB; the limit is compute time, not memory.

## 7.3 Learning-rate schedule

if step <= 500:                      # linear warmup

lr = 6e-4 * step / 500

else:                                # cosine decay to 6e-5

p  = (step - 500) / (15265 - 500)

lr = 6e-5 + 0.5 * (1 + cos(pi * p)) * (6e-4 - 6e-5)

## 7.4 Loss curve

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

## 7.5 Interruption and exact resume

The first long run stopped at about update 12,550 (the log ends without an error). Training was resumed from the step-12,500 checkpoint. The resume restored the model weights, AdamW optimizer moments, the Python / NumPy / Torch / CUDA random-number states and the data-sampler state, and verified that the configuration was unchanged ("RESTORE VERIFIED" in logs/natural/fineweb_edu_v1/resume_12500.stdout.log). The resumed run behaved exactly as an uninterrupted run would, and finished at update 15,265.
