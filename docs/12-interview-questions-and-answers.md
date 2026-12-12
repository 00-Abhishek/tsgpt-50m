## 12.1 Project overview

Q. Tell me about this project in one minute.

I built a GPT-style language model from scratch in PyTorch: my own tokenizer, model code, training loop and evaluation. I pretrained a 50-million-parameter model on one billion tokens of educational web text on a single 8 GB RTX 4060 Ti in about 4.6 hours, reaching validation perplexity 27.5. I then instruction-tuned it on Alpaca and benchmarked it on HellaSwag, where it scores 28.2% against a 25% random baseline. Along the way I learned why data scale matters: an earlier hand-curated corpus of 2 million tokens overfitted badly, which is why I moved to FineWeb-Edu.

Q. Why is it called TSGPT if the final model was not trained on transcripts?

The project started as a model for YouTube transcripts, and the first version used transcript data. For the main 50M run I needed a large corpus with clear licensing and quality, and the transcript data had not passed my own approval checks, so I switched to FineWeb-Edu. I kept the name because it tells the project's history, and I state the actual training data everywhere I report results.

Q. Why build from scratch instead of fine-tuning an existing model?

To understand every part of the pipeline: tokenisation, attention, initialisation, mixed precision, learning-rate schedules, checkpointing and evaluation. Fine-tuning hides most of these. The trade-off is that a from-scratch 50M model is much weaker than fine-tuning a pretrained model, and I say that openly.

Q. What is the most important thing you learned?

That data quantity and quality decide the outcome more than model code. My curated 206k-token experiment reached train perplexity 2.95 but validation perplexity 5,018: pure memorisation. With 1B tokens, train and validation loss stayed within 0.1 of each other.

Q. Is the model useful?

Not as a product. It writes fluent English but makes up facts. Its value is as a fully understood, reproducible baseline and as evidence that I can run a complete LLM training pipeline.

## 12.2 Architecture and transformers

Q. Why decoder-only?

For next-token generation, a decoder-only model is the simplest: one stack with causal (masked) self-attention, trained with one objective, predicting the next token. Encoder-decoder models are designed for input-to-output tasks like translation.

Q. What does causal self-attention do?

Each position builds its output as a weighted average of value vectors from itself and earlier positions. Weights come from softmax(QKᵀ/√d). The causal mask blocks attention to future tokens, so the model cannot cheat during training.

Q. Why divide by √d in attention?

Dot products of d-dimensional vectors grow with d. Without scaling, softmax saturates, gradients vanish and training stalls. Dividing by √64 = 8 keeps the scores in a reasonable range.

Q. Why multiple heads?

Each head can attend to a different kind of relationship (nearby words, the subject of a sentence, matching brackets). 10 heads of 64 dimensions cost the same as one 640-dimension head but give more variety.

Q. Pre-norm vs post-norm?

I use pre-norm: LayerNorm before attention and MLP, inside the residual branch. It gives a clean residual path from input to output and trains more stably, especially without careful warmup. GPT-2 and most modern LLMs use pre-norm.

Q. What is weight tying?

The output projection reuses the token-embedding matrix. It saves 10.5M parameters (about 21% of the model) and usually improves quality, because the same vector represents a token on input and output.

Q. Why learned position embeddings and not RoPE?

Learned embeddings are the GPT-2 design and are simple to implement and verify. RoPE generalises better to longer contexts and is used in modern models (LLaMA); it is a sensible upgrade for the next version.

Q. How did you calculate 50,202,880 parameters?

Token embedding 16,384×640 = 10.49M, position 512×640 = 0.33M, each block 4.92M (attention 1.64M, MLP 3.28M, LayerNorms 2,560) × 8 = 39.39M, final LayerNorm 1,280. The total matches the script's count exactly.

## 12.3 Tokenizer

Q. What is BPE?

Byte Pair Encoding starts from single bytes and repeatedly merges the most frequent adjacent pair into a new token until the vocabulary is full. Common words become single tokens; rare words split into pieces, so nothing is out-of-vocabulary.

Q. Why a 16k vocabulary instead of GPT-2's 50k?

In a 50M model, a 50k vocabulary would put about 32M parameters in the embedding table alone. 16k keeps it at 10.5M, leaving more capacity for transformer layers, and IDs fit in uint16. The cost is slightly longer token sequences.

Q. Why train your own tokenizer?

So it matches the corpus statistics, and so the whole pipeline is my own. Every checkpoint stores the tokenizer's SHA-256, so a model can never be used with the wrong tokenizer.

## 12.4 Training

Q. How did a 50M model fit in 8 GB?

It used only 1.64 GB. Weights, gradients and AdamW states for 50M parameters are roughly 0.8 GB; BF16 autocast halves activation memory; a micro-batch of 4 keeps activations small; gradient accumulation (×32) still gives an effective batch of 65,536 tokens. The real constraint was compute time.

Q. What is gradient accumulation?

Run several small forward/backward passes and add up their gradients before one optimizer step. It simulates a large batch on a small GPU.

Q. Why BF16 and not FP16?

BF16 has the same exponent range as FP32, so it does not overflow or underflow the way FP16 can, and it needs no loss scaling. Ada GPUs like the 4060 Ti support it natively. Cross-entropy is still computed in FP32 for accuracy.

Q. Why warmup and cosine decay?

At the start, Adam's moment estimates are unreliable and a full learning rate can make loss spike or diverge, so it ramps up over 500 updates. Cosine decay then lowers the rate smoothly so the model settles into a good minimum.

Q. Why AdamW with β2 = 0.95?

AdamW applies weight decay separately from the gradient update, which works better than L2 inside Adam. β2 = 0.95 makes the second-moment estimate react faster, which reduces instability in large-batch transformer training.

Q. Why not apply weight decay to biases and LayerNorm?

They are 1-D scale and shift parameters. Pushing them toward zero does not regularise anything useful and can hurt training.

Q. What does gradient clipping do?

If the overall gradient norm exceeds 1.0, all gradients are scaled down. One bad batch then cannot cause a huge destructive update.

Q. How do you know the model is not overfitting?

Train loss 3.232 and validation loss 3.325 at the end are close, and validation loss fell at every evaluation. The data was seen only once (0.99998 epochs), so memorisation is unlikely.

Q. What happened when training was interrupted?

It stopped near update 12,550. I resumed from the 12,500 checkpoint, restoring weights, optimizer moments, all random-number states and the data-sampler state, and a verification step confirmed the configuration was unchanged before training continued.

Q. How long did it take, and how fast was it?

About 16,500 seconds (4.6 hours) at roughly 60,000 tokens per second.

## 12.5 Evaluation

Q. What is perplexity?

The exponential of the average cross-entropy loss. It is the effective number of tokens the model is choosing between at each step: 27.5 for this model versus 16,384 for a random guess.

Q. Why is the clean-holdout perplexity (47.4) higher than validation (27.5)?

Validation comes from the same distribution as training (FineWeb-Edu). The clean holdout is technical documentation written after the data snapshot: a different style and never seen. The gap measures how well the model generalises outside its training distribution.

Q. What is HellaSwag and how is it scored?

4-way commonsense sentence completion. For each ending I sum the log-probabilities of its tokens given the context and pick the highest. acc_norm divides by ending length in bytes so longer endings are not unfairly penalised. Random chance is 25%; my model gets 28.17%.

Q. Why only 28%?

Benchmark accuracy grows with parameters and training tokens. GPT-2 small, with 124M parameters and much more data, gets about 31%. My result is in line with that scaling.

Q. What is data contamination and did you check for it?

Contamination means test text also appears in training, which inflates scores. I found that 10 of 200 sampled windows of my Alice in Wonderland test set matched training data, so I reported it as contaminated and built a separate clean holdout.

## 12.6 Instruction tuning

Q. Pretraining vs SFT?

Pretraining teaches language and knowledge by predicting the next token on raw text (1B tokens here). Supervised fine-tuning teaches a format, following instructions, from about 10M tokens of prompt-response pairs, starting from the pretrained weights.

Q. Why mask the prompt tokens?

The model should learn to produce answers, not to predict the user's question. Prompt positions get label -100, so cross-entropy ignores them; 8.0M of the 9.9M training tokens contributed to the loss.

Q. Why are the SFT answers still wrong?

SFT changes behaviour, not knowledge. A 50M model trained on 1B tokens holds very little factual knowledge, so it produces well-formatted answers with wrong content.

## 12.7 Engineering and judgement

Q. How did you make the results reproducible?

Pinned dataset revisions, deterministic hash splits, a fixed seed, SHA-256 checks on tokenizer, data and checkpoints, and every config and result saved as JSON.

Q. What would you do with more compute?

Train a ~124M model on 2.5B+ tokens, switch to RoPE and a 32k vocabulary, add more benchmarks (ARC-Easy, PIQA, LAMBADA), and try torch.compile on Linux for speed.

Q. What would you do differently?

Start with a large public corpus such as FineWeb-Edu from day one, and benchmark earlier. I spent a long time curating a small corpus before learning that 2M tokens cannot train a 50M model.

## 12.8 Behavioural questions using this project

Q. Tell me about a failure.

My carefully curated educational corpus produced a model with train perplexity 2.95 but validation perplexity 5,018. I had optimised for data cleanliness and ignored scale. I analysed the gap, recognised overfitting, ran a TinyStories replication to validate the recipe at 100M tokens, and then moved to FineWeb-Edu at 1B tokens, where train and validation loss stayed close.

Q. Tell me about a time you found a problem in your own results.

My first HellaSwag smoke test gave 38.5% on 200 items. Before reporting it I ran all 10,042 items and got 28.17%, because the first items are easier. I also found my Alice test set was partly contaminated. In both cases I reported the honest number.

Q. How do you handle setbacks?

When training stopped at update 12,550 after hours of work, I did not restart from zero. Because I had built full-state checkpointing earlier, I resumed from 12,500 and verified that the restored state matched.
