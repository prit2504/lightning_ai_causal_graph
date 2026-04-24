#!/usr/bin/env python3
"""
Causal Graph Sandbox — GRPO Training Script (no SFT)

Standalone script for Kaggle/Colab T4 GPU.
Trains a Qwen2.5-3B-Instruct LoRA agent with GRPO to discover causal graphs.

Usage (on Kaggle):
    %cd /kaggle/working/causal-graph-sandbox
    %run training/train_grpo_script.py
"""

import os
import sys
import gc
import re
import json

# ── 0. Environment setup ────────────────────────────────────────────────
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, ".")

# ── 1. Verify environment imports ────────────────────────────────────────
from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel
from causal_graph_sandbox.reward.reward_calculator import RewardCalculator
from causal_graph_sandbox.server.causal_environment import CausalDiscoveryEnvironment
from causal_graph_sandbox.config import DEFAULT_CONFIG, EnvironmentConfig
print("✅ Environment imported successfully!")

# ── 2. Quick environment smoke test ─────────────────────────────────────
env = CausalDiscoveryEnvironment(EnvironmentConfig(intervention_budget=5))
obs = env.reset(seed=42)
print(f"Variables: {obs.metadata['variables']}")
result = env._handle_observe(obs.metadata["variables"][0])
print(f"Observation correlations: {list(result['correlations'].keys())}")
result = env._handle_submit_graph()
print(f"Final reward: {result['final_reward']:.4f}")
print("✅ Environment works!")
del env, obs, result
gc.collect()

# ── 3. Load model with Unsloth ──────────────────────────────────────────
import torch
from unsloth import FastLanguageModel

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct"
MAX_SEQ_LENGTH = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    dtype=None,
)

# Prevent warnings from TRL's generate call
model.generation_config.max_length = None

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

print(f"Model loaded: {model.config._name_or_path}")
print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ── 4. Build GRPO training dataset ──────────────────────────────────────
from training.dataset_builder import build_training_dataset

dataset = build_training_dataset(
    tokenizer,
    n_graphs=1500,
    seed=42,
    mid_episode_ratio=0.5,
)
print(f"Generated {len(dataset)} training prompts")
print(f"Sample prompt (first 400 chars):\n{dataset[0]['prompt'][:400]}")

# ── 5. Import and smoke-test reward functions ───────────────────────────
from training.reward_functions import combined_reward, _extract_json_actions, DEFAULT_REWARD_FUNCS

def parse_action(text):
    """Extract first action dict from a completion (used in eval/demo)."""
    actions = _extract_json_actions(text)
    return actions[0] if actions else None

test_completions = [
    [{"content": '<thinking>I should intervene on X0.</thinking><action>{"action_type": "intervene", "variable": "X0", "value": 5.0}</action>'}],
    [{"content": "I think X0 causes X1."}],
    [{"content": '<action>{"action_type": "observe", "variable": "X0"}</action>'}],
]
dummy_prompts = ["Episode seed: 42\n"] * 3
test_rewards = combined_reward(test_completions, prompts=dummy_prompts)
print(f"Test rewards: {test_rewards}")
print("✅ Reward function works!")

# ── 6. Configure GRPO training ──────────────────────────────────────────
import yaml
from trl import GRPOConfig, GRPOTrainer

with open("training/grpo_config.yaml") as f:
    cfg = yaml.safe_load(f)

t = cfg["training"]
g = cfg["grpo"]

training_args = GRPOConfig(
    # output & steps
    output_dir                  = t["output_dir"],
    max_steps                   = t["max_steps"],
    # batch / accumulation
    per_device_train_batch_size = t["per_device_train_batch_size"],
    gradient_accumulation_steps = t["gradient_accumulation_steps"],
    # learning rate
    learning_rate               = t["learning_rate"],
    lr_scheduler_type           = t["lr_scheduler_type"],
    warmup_ratio                = t["warmup_ratio"],
    optim                       = t["optim"],
    # gradient clipping — v3: prevents catastrophic explosions (step 29 had loss=176M)
    max_grad_norm               = t.get("max_grad_norm", 1.0),
    # precision — fp16 for T4 (no native bf16)
    fp16                        = False,
    bf16                        = True,
    # logging / saving
    logging_steps               = t["logging_steps"],
    save_steps                  = t["save_steps"],
    report_to                   = t["report_to"],
    # GRPO-specific
    num_generations             = g["num_generations"],
    max_prompt_length           = g["max_prompt_length"],
    max_completion_length       = g["max_completion_length"],
    beta                        = g["beta"],
    temperature                 = g["temperature"],
)

trainer = GRPOTrainer(
    model=model,
    args=training_args,
    tokenizer=tokenizer,
    train_dataset=dataset,
    reward_funcs=DEFAULT_REWARD_FUNCS,
)

print("GRPO Trainer configured (v3 — reward fix)")
print(f"  Max steps       : {training_args.max_steps}")
print(f"  Num generations : {training_args.num_generations}")
print(f"  Effective batch : {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"  beta (KL coeff) : {training_args.beta}")
print(f"  max_grad_norm   : {training_args.max_grad_norm}")
print(f"  temperature     : {g['temperature']}")

# ── 7. Train! ───────────────────────────────────────────────────────────
gc.collect()
torch.cuda.empty_cache()
print("\n🚀 Starting GRPO training...")
trainer.train()
print("✅ Training complete!")

# ── 8. Save LoRA adapter ────────────────────────────────────────────────
model.save_pretrained("causal-agent-lora-v3")
tokenizer.save_pretrained("causal-agent-lora-v3")
print("✅ LoRA adapter saved to causal-agent-lora-v3/")

# ── 9. Evaluate ─────────────────────────────────────────────────────────
import numpy as np
from training.prompt_template import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

def evaluate_model(model, tokenizer, n_episodes=20, seed=999, max_steps=50):
    """Run multi-step evaluation episodes and report submit_graph metrics."""
    FastLanguageModel.for_inference(model)
    results = []

    for i in range(n_episodes):
        env = CausalDiscoveryEnvironment(EnvironmentConfig(max_episode_steps=max_steps))
        env.reset(seed=seed + i)

        known_pair_corrs = {}
        action_history = []

        for step in range(1, max_steps + 1):
            status = env._get_episode_status()
            variables = status.get("variables", [])
            budget = status.get("budget_remaining", 0)
            edges = status.get("belief_graph_edges", [])
            confounders = status.get("confounder_hypotheses", [])
            done = status.get("done", False)
            if done:
                break

            if known_pair_corrs:
                items = sorted(known_pair_corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)
                corr_lines = [f"  {a} <-> {b}: {c:+.3f}" for (a, b), c in items[:25]]
                correlations_str = "\n".join(corr_lines)
            else:
                correlations_str = "(Discover correlations by observing variables)"

            history_str = "\n".join(action_history[-5:]) if action_history else "(none yet)"
            user_msg = USER_PROMPT_TEMPLATE.format(
                variables=", ".join(variables),
                step=step,
                max_steps=max_steps,
                budget_remaining=budget,
                belief_edges=edges if edges else "(empty)",
                confounder_hypotheses=confounders if confounders else "none",
                correlations=correlations_str,
                action_history=history_str,
            )
            prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            input_text = tokenizer.apply_chat_template(prompt, tokenize=False)
            inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=256, temperature=0.3, do_sample=True
                )
            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            action = parse_action(response)
            if not action:
                action = {"action_type": "observe", "variable": variables[0] if variables else "X0"}

            atype = action.get("action_type")
            result = None
            if atype == "observe":
                result = env._handle_observe(action.get("variable", ""))
                var = result.get("variable")
                corrs = result.get("correlations")
                if isinstance(var, str) and isinstance(corrs, dict):
                    for other, cv in corrs.items():
                        if isinstance(other, str) and other != var:
                            try:
                                c = float(cv)
                            except Exception:
                                continue
                            a, b = sorted((var, other))
                            known_pair_corrs[(a, b)] = c
            elif atype == "intervene":
                result = env._handle_intervene(
                    action.get("variable", ""), float(action.get("value", 0.0))
                )
            elif atype == "add_edge":
                result = env._handle_add_edge(action.get("source", ""), action.get("target", ""))
            elif atype == "remove_edge":
                result = env._handle_remove_edge(action.get("source", ""), action.get("target", ""))
            elif atype == "hypothesize_confounder":
                nodes = action.get("affected_nodes", "")
                node_list = [n.strip() for n in str(nodes).split(",") if n.strip()]
                result = env._handle_hypothesize_confounder(node_list)
            elif atype == "submit_graph":
                result = env._handle_submit_graph()
                results.append(result.get("metrics", {}))
                break
            else:
                result = env._handle_observe(variables[0] if variables else "X0")

            action_history.append(f"Step {step}: {atype}({action}) -> {result}")
        else:
            result = env._handle_submit_graph()
            results.append(result.get("metrics", {}))

    keys = results[0].keys() if results else []
    avg = {k: float(np.mean([r.get(k, 0) for r in results])) for k in keys}
    return avg

print("\nRunning evaluation (this takes a few minutes)...")
trained_metrics = evaluate_model(model, tokenizer, n_episodes=20)
print("\n📊 Trained Model Results:")
for k, v in trained_metrics.items():
    print(f"   {k}: {v:.3f}")

# ── 10. Plot training loss ──────────────────────────────────────────────
try:
    import matplotlib.pyplot as plt

    if hasattr(trainer, "state") and trainer.state.log_history:
        steps = [h["step"] for h in trainer.state.log_history if "loss" in h]
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(steps, losses, color="#4ECDC4", linewidth=1.5)
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Loss")
        ax.set_title("GRPO Training Loss", fontweight="bold")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("training_loss.png", dpi=150)
        plt.show()
        print("✅ Training curve saved!")
    else:
        print("No training history available.")
except ImportError:
    print("matplotlib not available, skipping plot.")

print("\n🎉 Done! LoRA adapter saved to causal-agent-lora/")
