## 14.1 Resume entry

TSGPT-50M: GPT Language Model from Scratch | PyTorch, CUDA, Hugging Face Tokenizers

Pretrained a 50M-parameter decoder-only transformer from random initialisation on 1B FineWeb-Edu tokens on a single 8 GB GPU (RTX 4060 Ti) using BF16 mixed precision and gradient accumulation

Reached validation perplexity 27.5 and 28.2% zero-shot HellaSwag accuracy (random baseline 25%), evaluated with lm-evaluation-harness-style scoring

Instruction-tuned on 50.7k Alpaca pairs with response-only loss; built a custom 16k BPE tokenizer and a hash-verified, exactly resumable checkpoint and data pipeline

## 14.2 Thirty-second spoken pitch

"I built a GPT model from scratch: tokenizer, transformer, training loop and evaluation, all in PyTorch. I trained a 50-million-parameter version on a billion tokens on my own 8 GB GPU in under five hours. It reaches perplexity 27.5 and beats random on the HellaSwag benchmark. The biggest lesson was that data scale matters more than clever code: my first, hand-curated dataset was too small and the model just memorised it."

## 14.3 Commands

cd <project-root>

.\.venv\Scripts\activate

python sample.py "The water cycle is"   # generate text on CPU

python eval_hellaswag.py --limit 200     # quick smoke test

python eval_hellaswag.py                 # full HellaSwag (~1 min)

python app_v02.py                        # Gradio demo (v0.2 model)
