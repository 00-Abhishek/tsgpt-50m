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
