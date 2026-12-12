## 6.1 Pretraining corpus: FineWeb-Edu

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

## 6.2 Tokenizer

Byte-level BPE trained on the corpus itself with vocabulary 16,384 and min_frequency 2.

Special tokens: <pad>, <unk>, <bos>, <eos>, <|endoftext|>.

Byte-level means any UTF-8 text can be encoded; nothing becomes an unknown token.

16,384 < 65,536, so every token ID fits in 2 bytes (uint16), which halves disk and RAM use compared with int32.

## 6.3 Earlier curated corpus (kept for the story)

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
