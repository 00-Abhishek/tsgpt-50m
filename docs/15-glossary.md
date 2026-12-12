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
