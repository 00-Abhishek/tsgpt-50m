## 8.1 Perplexity on three kinds of text

| Evaluation set | Loss | Perplexity | What it tells you |
| --- | --- | --- | --- |
| FineWeb-Edu validation (976,299 targets) | 3.313 | 27.46 | In-distribution quality |
| Alice in Wonderland (40,891 targets) | 3.483 | 32.57 | Older literary English; 10 of 200 sampled windows also appeared in training, so not a clean test |
| Clean holdout (42,595 targets) | 3.858 | 47.36 | Recent documentation text kept out of training: the honest generalisation number |

The clean holdout came from four documentation sources (labelled python314, pandas30, scipy116 and python315 in the report). The hardest was scipy116 (perplexity 65.9), which is dense technical writing.

Perplexity = e^(loss). A perplexity of 27.5 means that, on average, the model is as uncertain as if it were choosing among about 27 equally likely next tokens, compared with 16,384 for a random guess.

## 8.2 HellaSwag benchmark

HellaSwag is a commonsense sentence-completion benchmark: each item gives a context and four possible endings, and the model must choose the most plausible one. Random guessing scores 25%.

| Metric | TSGPT-50M | Random | GPT-2 small (124M, for reference) |
| --- | --- | --- | --- |
| acc_norm (headline) | 28.17% | 25.00% | ≈31% |
| acc | 27.28% | 25.00% | ≈29% |
| Items | 10,042 (full validation set) |  |  |
| Run time | 49 seconds on the RTX 4060 Ti |  |  |

Method (eval_hellaswag.py): for each ending, compute the sum of log-probabilities of the ending tokens given the context. acc picks the highest sum; acc_norm divides by the ending's length in bytes first, so long endings are not penalised for having more tokens. Text clean-up follows lm-evaluation-harness.

Check of the script: the batched, padded scoring was verified against a one-sequence-at-a-time reference (difference below 0.00001), and a random model scored about 25%, as it should.

Interpretation: +3.2 points above chance, about half the gap to GPT-2 small, with roughly 40% of its parameters and far less training data.

Do not quote:  The 200-item smoke test gave 38.5%. The validation file starts with easier items, so a partial run overstates accuracy. Only the full 10,042-item result counts.

## 8.3 What the generated text looks like

Prompt: "The water in the shallow dish slowly disappeared because"

Output (excerpt): "…of its internal recharge. Bangladesh is currently among the countries that have been showing signs of declining water quality…"

The text is grammatical and on a related topic, but it drifts away from the question, invents facts and sometimes repeats itself. That is normal for a 50M base model: it has learned the form of English much better than facts or reasoning.
