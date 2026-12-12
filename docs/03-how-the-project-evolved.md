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
