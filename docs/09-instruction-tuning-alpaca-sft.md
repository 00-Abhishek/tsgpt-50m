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
