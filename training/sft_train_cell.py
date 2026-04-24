# ── SFT warm-start cell (paste into notebook) ──────────────────────────
# Optional: SFT warm-start before GRPO
# (set `sft.enabled: true` in training/grpo_config.yaml)
import os
import yaml
import gc
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from training.sft_dataset_builder import build_sft_dataset

with open("training/grpo_config.yaml") as f:
    cfg = yaml.safe_load(f)

sft_cfg = cfg.get("sft", {})
if sft_cfg.get("enabled", False):
    from trl import SFTTrainer
    from transformers import TrainingArguments

    sft_dataset = build_sft_dataset(
        tokenizer,
        n_graphs=sft_cfg.get("n_graphs", 300),
        seed=sft_cfg.get("seed", 42),
        mid_episode_ratio=sft_cfg.get("mid_episode_ratio", 0.4),
    )

    sft_args = TrainingArguments(
        output_dir=sft_cfg.get("output_dir", "./causal-agent-sft-checkpoints"),
        max_steps=sft_cfg.get("max_steps", 200),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=sft_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=float(sft_cfg.get("learning_rate", 2e-4)),
        fp16=True,
        bf16=False,
        logging_steps=sft_cfg.get("logging_steps", 10),
        save_steps=sft_cfg.get("save_steps", 100),
        report_to=sft_cfg.get("report_to", "none"),
    )

    # FIX: DataCollatorForCompletionOnlyLM fails with Qwen2.5 because
    # <|im_start|> is a special token that tokenizes differently standalone
    # vs in-context, so the collator never finds the boundary → all labels
    # become -100 → loss = 0 (int) → .mean() crash.
    #
    # For a short SFT warm-start (200-300 steps to teach output format),
    # training on the full text (prompt + completion) works perfectly fine.
    # The prompt tokens actually help the model learn the input format too.

    sft_trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=sft_dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=512,
    )

    gc.collect()
    torch.cuda.empty_cache()
    sft_trainer.train()
    print("✅ SFT warm-start complete")
else:
    print("SFT disabled (set `sft.enabled: true` in training/grpo_config.yaml to run).")
