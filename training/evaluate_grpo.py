#!/usr/bin/env python3
"""
Causal Graph Sandbox — GRPO Evaluation Script (standalone)

Loads a trained LoRA checkpoint and runs multi-step evaluation episodes
against fresh causal graphs, reporting submit_graph metrics.

Usage:
    python training/evaluate_grpo.py                              # defaults: checkpoint-50
    python training/evaluate_grpo.py --checkpoint checkpoint-30   # specific checkpoint
    python training/evaluate_grpo.py --n_episodes 50              # more episodes
    python training/evaluate_grpo.py --all_checkpoints            # evaluate ALL checkpoints
    python training/evaluate_grpo.py --print_response             # debug: print raw model output
"""

import os
import sys
import gc
import re
import json
import argparse
import warnings

# Suppress noisy warnings
warnings.filterwarnings("ignore", message=".*max_new_tokens.*max_length.*")
warnings.filterwarnings("ignore", message=".*AttentionMaskConverter.*")
warnings.filterwarnings("ignore", category=FutureWarning)

# ── 0. Environment setup ────────────────────────────────────────────────
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# ── 1. Import environment ───────────────────────────────────────────────
from causal_graph_sandbox.server.causal_environment import CausalDiscoveryEnvironment
from causal_graph_sandbox.config import EnvironmentConfig
from training.reward_functions import _extract_json_actions
from training.prompt_template import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

print("✅ Environment imported successfully!")

# ── Token budget ─────────────────────────────────────────────────────────
# Model was trained with max_seq_length=2048. Reserve 256 for generation.
MAX_INPUT_TOKENS = 1700  # conservative: leave room for generation


def parse_action(text):
    """Extract first action dict from a completion."""
    actions = _extract_json_actions(text)
    return actions[0] if actions else None


def _summarize_action(step, action, result):
    """Create a concise one-line summary of an action+result for history."""
    atype = action.get("action_type", "?")

    if atype == "observe":
        var = action.get("variable", "?")
        corrs = result.get("correlations", {}) if isinstance(result, dict) else {}
        # Only mention top 3 strongest correlations
        if isinstance(corrs, dict) and corrs:
            filtered = {k: v for k, v in corrs.items()
                        if k != var and isinstance(v, (int, float))}
            top = sorted(filtered.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
            corr_str = ", ".join(f"{k}:{v:+.2f}" for k, v in top)
            return f"Step {step}: observe({var}) → corrs: {corr_str}"
        return f"Step {step}: observe({var}) → no strong correlations"

    elif atype == "intervene":
        var = action.get("variable", "?")
        val = action.get("value", "?")
        effects = result.get("effects_on_other_variables", {}) if isinstance(result, dict) else {}
        if isinstance(effects, dict) and effects:
            causal = [k for k, v in effects.items()
                      if isinstance(v, dict) and v.get("likely_causal")]
            return f"Step {step}: intervene({var}={val}) → causal on: {causal if causal else 'none'}"
        return f"Step {step}: intervene({var}={val}) → no effects detected"

    elif atype == "add_edge":
        return f"Step {step}: add_edge({action.get('source','?')}→{action.get('target','?')})"

    elif atype == "remove_edge":
        return f"Step {step}: remove_edge({action.get('source','?')}→{action.get('target','?')})"

    elif atype == "hypothesize_confounder":
        return f"Step {step}: hypothesize_confounder({action.get('affected_nodes','?')})"

    elif atype == "submit_graph":
        return f"Step {step}: submit_graph"

    else:
        return f"Step {step}: {atype}"


def evaluate_model(model, tokenizer, n_episodes=20, seed=999, max_steps=50,
                   verbose=False, print_response=False):
    """Run multi-step evaluation episodes and report submit_graph metrics."""
    import torch
    import numpy as np
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    results = []
    action_type_counts = {}  # track action distribution across all episodes

    for i in range(n_episodes):
        env = CausalDiscoveryEnvironment(EnvironmentConfig(max_episode_steps=max_steps))
        env.reset(seed=seed + i)

        known_pair_corrs = {}
        action_history_summaries = []  # concise summaries only
        ep_action_counts = {}

        if verbose:
            print(f"\n{'='*60}")
            print(f"Episode {i+1}/{n_episodes} (seed={seed+i})")
            print(f"{'='*60}")

        for step in range(1, max_steps + 1):
            status = env._get_episode_status()
            variables = status.get("variables", [])
            budget = status.get("budget_remaining", 0)
            edges = status.get("belief_graph_edges", [])
            confounders = status.get("confounder_hypotheses", [])
            done = status.get("done", False)
            if done:
                break

            # Build correlations string — cap at top 10
            if known_pair_corrs:
                items = sorted(known_pair_corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)
                corr_lines = [f"  {a} <-> {b}: {c:+.3f}" for (a, b), c in items[:10]]
                correlations_str = "\n".join(corr_lines)
            else:
                correlations_str = "(Discover correlations by observing variables)"

            # Build history — only last 3 entries, concise
            history_str = "\n".join(action_history_summaries[-3:]) if action_history_summaries else "(none yet)"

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
            inputs = tokenizer(input_text, return_tensors="pt", truncation=True,
                               max_length=MAX_INPUT_TOKENS).to(model.device)

            n_input_tokens = inputs["input_ids"].shape[1]
            if verbose and step <= 3:
                print(f"  [Token count: {n_input_tokens}]")

            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=256, temperature=0.3, do_sample=True
                )
            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )

            if print_response and step <= 5:
                print(f"  --- Raw response (step {step}) ---")
                print(f"  {response[:500]}")
                print(f"  --- End response ---")

            action = parse_action(response)
            if not action:
                action = {"action_type": "observe", "variable": variables[0] if variables else "X0"}

            atype = action.get("action_type")
            ep_action_counts[atype] = ep_action_counts.get(atype, 0) + 1
            action_type_counts[atype] = action_type_counts.get(atype, 0) + 1

            if verbose:
                print(f"  Step {step}: {atype} -> {json.dumps(action, default=str)[:100]}")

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
                if verbose:
                    metrics = result.get("metrics", {})
                    print(f"  ✅ Submitted! F1={metrics.get('f1', 0):.3f}, "
                          f"SHD={metrics.get('shd', '?')}")
                break
            else:
                result = env._handle_observe(variables[0] if variables else "X0")

            # Store CONCISE summary instead of full result dict
            action_history_summaries.append(_summarize_action(step, action, result))
        else:
            # Ran out of steps — force submit
            result = env._handle_submit_graph()
            results.append(result.get("metrics", {}))
            if verbose:
                metrics = result.get("metrics", {})
                print(f"  ⏰ Timeout submit. F1={metrics.get('f1', 0):.3f}, "
                      f"SHD={metrics.get('shd', '?')}")

        if verbose:
            print(f"  Action distribution: {ep_action_counts}")

    # ── Aggregate metrics ────────────────────────────────────────────────
    if not results:
        print("⚠️  No episodes completed with metrics.")
        return {}

    keys = results[0].keys()
    avg = {k: float(np.mean([r.get(k, 0) for r in results])) for k in keys}

    print(f"\n📊 Action type distribution across all episodes:")
    total_actions = sum(action_type_counts.values())
    for atype, count in sorted(action_type_counts.items(), key=lambda x: -x[1]):
        print(f"   {atype}: {count} ({100*count/total_actions:.1f}%)")

    return avg


def load_model_from_checkpoint(checkpoint_path, base_model="unsloth/Qwen2.5-3B-Instruct"):
    """Load the base model + LoRA adapter from a checkpoint directory."""
    import torch
    from unsloth import FastLanguageModel

    # Read adapter_config to get the actual base model used
    adapter_config_path = os.path.join(checkpoint_path, "adapter_config.json")
    if os.path.exists(adapter_config_path):
        with open(adapter_config_path) as f:
            adapter_cfg = json.load(f)
        saved_base = adapter_cfg.get("base_model_name_or_path", base_model)
        print(f"  Base model from checkpoint: {saved_base}")
    else:
        saved_base = base_model

    MAX_SEQ_LENGTH = 2048
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=saved_base,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    # Load the LoRA adapter weights
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, checkpoint_path)
    print(f"  LoRA adapter loaded from: {checkpoint_path}")
    print(f"  Total params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    return model, tokenizer


def find_checkpoints(base_dir):
    """Find all checkpoint directories, sorted by step number."""
    checkpoints = []
    if not os.path.isdir(base_dir):
        return checkpoints
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        if os.path.isdir(path) and name.startswith("checkpoint-"):
            try:
                step = int(name.split("-")[1])
                checkpoints.append((step, path))
            except (ValueError, IndexError):
                continue
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description="Evaluate GRPO-trained causal agent")
    parser.add_argument(
        "--checkpoint_dir",
        default="./causal-agent-checkpoints/causal-agent-checkpoints",
        help="Base directory containing checkpoint-* folders",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Specific checkpoint folder name (e.g. 'checkpoint-50'). "
             "If not set, uses the latest checkpoint.",
    )
    parser.add_argument(
        "--all_checkpoints",
        action="store_true",
        help="Evaluate ALL checkpoints and compare them.",
    )
    parser.add_argument(
        "--n_episodes", type=int, default=20,
        help="Number of evaluation episodes (default: 20)",
    )
    parser.add_argument(
        "--seed", type=int, default=999,
        help="Base seed for evaluation episodes (default: 999)",
    )
    parser.add_argument(
        "--max_steps", type=int, default=50,
        help="Max steps per episode (default: 50)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-episode action traces",
    )
    parser.add_argument(
        "--print_response", action="store_true",
        help="Print raw model responses (first 5 steps) for debugging",
    )
    args = parser.parse_args()

    import numpy as np

    # Find checkpoints
    all_ckpts = find_checkpoints(args.checkpoint_dir)

    if not all_ckpts:
        print(f"❌ No checkpoints found in {args.checkpoint_dir}")
        print("   Make sure the path contains checkpoint-* directories.")
        sys.exit(1)

    print(f"Found {len(all_ckpts)} checkpoint(s): {[f'step-{s}' for s, _ in all_ckpts]}")

    if args.all_checkpoints:
        ckpts_to_eval = all_ckpts
    elif args.checkpoint:
        ckpt_path = os.path.join(args.checkpoint_dir, args.checkpoint)
        if not os.path.isdir(ckpt_path):
            print(f"❌ Checkpoint not found: {ckpt_path}")
            sys.exit(1)
        step = int(args.checkpoint.split("-")[1])
        ckpts_to_eval = [(step, ckpt_path)]
    else:
        # Use latest checkpoint
        ckpts_to_eval = [all_ckpts[-1]]

    all_results = {}

    for step, ckpt_path in ckpts_to_eval:
        print(f"\n{'='*60}")
        print(f"🔍 Evaluating checkpoint-{step}")
        print(f"{'='*60}")

        model, tokenizer = load_model_from_checkpoint(ckpt_path)

        gc.collect()
        import torch
        torch.cuda.empty_cache()

        print(f"\nRunning {args.n_episodes} evaluation episodes...")
        metrics = evaluate_model(
            model, tokenizer,
            n_episodes=args.n_episodes,
            seed=args.seed,
            max_steps=args.max_steps,
            verbose=args.verbose,
            print_response=args.print_response,
        )

        all_results[step] = metrics
        print(f"\n📊 Checkpoint-{step} Results:")
        for k, v in metrics.items():
            print(f"   {k}: {v:.3f}")

        # Free memory before loading next checkpoint
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    # ── Summary comparison (if multiple checkpoints) ────────────────────
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("📊 CHECKPOINT COMPARISON")
        print(f"{'='*60}")

        # Get all metric keys
        metric_keys = list(next(iter(all_results.values())).keys())
        steps_sorted = sorted(all_results.keys())

        # Header
        header = f"{'Metric':<30}" + "".join(f"{'step-'+str(s):>12}" for s in steps_sorted)
        print(header)
        print("-" * len(header))

        for key in metric_keys:
            row = f"{key:<30}"
            for s in steps_sorted:
                val = all_results[s].get(key, 0)
                row += f"{val:>12.3f}"
            print(row)

    # ── Save results to file ────────────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)
    output_file = "outputs/grpo_eval_results.json"
    save_data = {
        "config": {
            "n_episodes": args.n_episodes,
            "seed": args.seed,
            "max_steps": args.max_steps,
        },
        "results": {str(k): v for k, v in all_results.items()},
    }
    with open(output_file, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n💾 Results saved to {output_file}")

    print("\n🎉 Evaluation complete!")


if __name__ == "__main__":
    main()
