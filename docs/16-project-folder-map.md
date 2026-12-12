| Path (inside <project-root>) | Contents |
| --- | --- |
| model\v02\ | GPT, TransformerBlock, CausalSelfAttention, GPTConfig |
| configs\natural\fineweb_edu_v1.json | Main pretraining configuration |
| scripts\natural\experiment\train_experiment.py | Pretraining engine (BF16, accumulation, cosine LR, exact resume) |
| scripts\natural\experiment\train_instruction_v1.py | Alpaca SFT |
| tokenizer\natural\fineweb_edu_v1\tokenizer.json | 16k byte-level BPE tokenizer |
| checkpoints\natural\fineweb_edu_v1\ | best.pt, latest.pt, step_12000/12500/15000/15265.pt |
| checkpoints\natural\alpaca_sft_v1\ | Instruction-tuned model and samples.json |
| reports\natural\fineweb_edu_v1\ | training_report, final_evaluation, final_samples, HellaSwag report |
| reports\natural\holdout_clean_v1\ | Clean held-out evaluation |
| logs\natural\ | stdout logs and TensorBoard event files |
| sample.py, eval_hellaswag.py, app_v02.py | Generation, benchmark, Gradio demo |
