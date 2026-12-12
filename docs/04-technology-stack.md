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
