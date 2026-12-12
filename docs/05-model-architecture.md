The model is a GPT-2-style pre-norm decoder-only transformer. Each token is converted to a vector, passed through 8 identical blocks, and turned back into a probability distribution over the 16,384-token vocabulary.

tokens [B, T]

-> token embedding (16384 x 640) + position embedding (512 x 640)

-> 8 x TransformerBlock:

x = x + Attention(LayerNorm(x))   # causal, 10 heads x 64 dims

x = x + MLP(LayerNorm(x))         # 640 -> 2560 -> 640, GELU

-> final LayerNorm

-> lm_head (tied to token embedding) -> logits [B, T, 16384]

## 5.1 Configuration

| Setting | Value | Why |
| --- | --- | --- |
| n_layer | 8 | Depth that fits the compute budget |
| n_head / head_dim | 10 / 64 | 64-dim heads are the standard GPT-2 choice |
| n_embd | 640 | Hidden size; must divide evenly by 10 heads |
| FFN size | 2,560 (4 × 640) | Standard 4× expansion |
| block_size (context) | 512 tokens | Enough for paragraphs; attention cost grows with T² |
| vocab_size | 16,384 | Small vocab keeps the embedding table affordable and fits in uint16 |
| dropout | 0.0 | Single pass over 1B tokens: little risk of overfitting |
| bias | true | GPT-2 convention |
| Weight tying | lm_head = token embedding | Saves 10.5M parameters |
| Attention kernel | F.scaled_dot_product_attention(is_causal=True) | Uses PyTorch's fused/flash attention path |

## 5.2 Where the 50,202,880 parameters are

| Component | Calculation | Parameters |
| --- | --- | --- |
| Token embedding (shared with output) | 16,384 × 640 | 10,485,760 |
| Position embedding | 512 × 640 | 327,680 |
| Attention per layer | 640×1920 + 1920 (QKV) + 640×640 + 640 (proj) | 1,640,960 |
| MLP per layer | 640×2560 + 2560 + 2560×640 + 640 | 3,280,000 |
| LayerNorms per layer | 2 × (640 + 640) | 2,560 |
| 8 layers | 8 × 4,923,520 | 39,388,160 |
| Final LayerNorm | 640 + 640 | 1,280 |
| Total |  | 50,202,880 |

This hand calculation matches the parameter count printed by the training script exactly, which is a good check to mention in an interview.

## 5.3 Initialisation

All Linear and Embedding weights: normal distribution, mean 0, std 0.02; biases zero.

Residual output projections (c_proj): std 0.02 / √(2 × n_layer). This keeps the residual stream from growing as layers are stacked (GPT-2 trick).
