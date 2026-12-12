| Limitation | Next step |
| --- | --- |
| Small model (50M) and data (1B tokens) | ~124M parameters on 2.5B+ tokens |
| Facts and reasoning are weak; outputs drift | Scale up; retrieval augmentation (RAG) for factual answers |
| Context only 512 tokens; learned positions | RoPE positional encoding; 1,024–2,048 context |
| Only one standard benchmark | Add ARC-Easy, PIQA, LAMBADA, WinoGrande |
| Eager mode on Windows | torch.compile or FlashAttention on Linux/WSL |
| Private, non-commercial data terms (Alpaca) | Separate licence review before any public release |
