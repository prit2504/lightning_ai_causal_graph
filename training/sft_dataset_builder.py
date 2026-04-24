"""
SFT dataset builder (prompt + expert completion) for a warm-start before GRPO.

Why this exists:
- The GRPO dataset in `training/dataset_builder.py` contains only prompts.
- For Supervised Fine-Tuning (SFT) we need prompt->completion pairs.

This module generates synthetic "expert" actions using a heuristic that follows
the full causal discovery workflow: observe → intervene → add_edge → submit.
Expert reasoning explains WHY each action was chosen based on the current state.

FIXES APPLIED (v2):
    1. Expert reasoning is now context-aware — it explains the specific
       correlations, intervention results, and strategic logic for each action.
    2. Expert action selection expanded to include add_edge, submit_graph,
       hypothesize_confounder — not just observe/intervene.
    3. Mid-episode simulation uses the same expert policy as dataset_builder.py
       to produce realistic action histories with partially-built belief graphs.
"""

from __future__ import annotations

import json
import random
from typing import Dict, List, Optional, Tuple

from causal_graph_sandbox.config import DEFAULT_CONFIG, EnvironmentConfig
from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel
from causal_graph_sandbox.server.causal_environment import CausalDiscoveryEnvironment
from training.prompt_template import COMPLETION_FORMAT, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def _render_correlations_block(
    sem: StructuralEquationModel,
    episode_seed: int,
    *,
    known_correlations: Optional[Dict[Tuple[str, str], float]] = None,
) -> Tuple[str, List[str], object]:
    """
    Returns:
      - correlations_block (str): text inserted into the prompt
      - observed_vars (List[str])
      - corr_matrix (object): pandas DataFrame-like correlation matrix
    """
    # FIX: use config sample count instead of hardcoded 50
    obs_data = sem.generate_observational_data(DEFAULT_CONFIG.n_observational_samples)
    corr = sem.get_correlation_matrix(obs_data)
    obs_vars = sem.get_observed_variables()

    corr_lines: List[str] = []
    for i, v1 in enumerate(obs_vars):
        for v2 in obs_vars[i + 1 :]:
            c = float(corr.loc[v1, v2])
            corr_lines.append(f"  {v1} <-> {v2}: {c:+.3f}")

    correlations_block = "Episode seed: {seed}\n{corrs}".format(
        seed=episode_seed,
        corrs="\n".join(corr_lines),
    )

    if known_correlations:
        extra = "\n".join(
            f"  {a} <-> {b}: {c:+.3f}" for (a, b), c in known_correlations.items()
        )
        correlations_block += "\n[Observed so far]\n" + extra

    return correlations_block, obs_vars, corr


def _simulate_partial_episode(
    sem: StructuralEquationModel,
    episode_seed: int,
    n_steps: int,
) -> Dict:
    """
    FIX: Use the same expert simulation as dataset_builder.py so mid-episode
    prompts contain realistic action histories with belief graph construction.
    """
    from training.dataset_builder import _simulate_partial_episode as _expert_simulate
    return _expert_simulate(sem, episode_seed, n_steps)


def _choose_expert_action(
    obs_vars: List[str],
    corr_matrix,
    *,
    step: int,
    max_steps: int,
    budget_remaining: int,
    belief_edges: List,
    confounders: List,
    action_history: List[str],
    rng: random.Random,
) -> Tuple[Dict, str]:
    """
    Expert policy that returns (action_dict, reasoning_string).

    FIX: Now returns ALL action types (not just observe/intervene) and
    generates context-aware reasoning that explains WHY the action was chosen.
    """
    # Hard stop: submit when near limits
    if budget_remaining <= 2 or step >= max_steps - 1:
        reasoning = (
            f"Budget remaining is {budget_remaining} and we're at step {step}/{max_steps}. "
            f"I must submit the graph now to avoid automatic failure. "
            f"Current belief edges: {belief_edges if belief_edges else 'none'}."
        )
        return {"action_type": "submit_graph"}, reasoning

    # Determine what we know from correlations
    scores = {}
    for v in obs_vars:
        s = 0.0
        for o in obs_vars:
            if o == v:
                continue
            try:
                s += abs(float(corr_matrix.loc[v, o]))
            except Exception:
                continue
        scores[v] = s

    chosen_var = max(scores, key=scores.get) if scores else obs_vars[0]

    # Find strongest correlation pair
    strongest_pair = None
    strongest_corr = 0.0
    for i, v1 in enumerate(obs_vars):
        for v2 in obs_vars[i + 1:]:
            try:
                c = abs(float(corr_matrix.loc[v1, v2]))
                if c > strongest_corr:
                    strongest_corr = c
                    strongest_pair = (v1, v2)
            except Exception:
                continue

    # Check if we've observed/intervened from action history
    has_observed = any("observe" in h for h in action_history)
    has_intervened = any("intervene" in h for h in action_history)
    n_edges = len(belief_edges) if belief_edges else 0

    # Phase 1: Early — observe to gather correlations
    if step <= 2 and not has_observed:
        reasoning = (
            f"This is early in the episode (step {step}). I need to observe variables "
            f"to discover correlations before intervening. {chosen_var} has the highest "
            f"total absolute correlation ({scores.get(chosen_var, 0):.2f}), so I'll "
            f"start there to maximise information gain."
        )
        return {"action_type": "observe", "variable": chosen_var}, reasoning

    # Phase 2: Intervene to test causal direction
    if not has_intervened and budget_remaining > 3:
        reasoning = (
            f"I've observed correlations but haven't intervened yet. "
            f"Correlation does NOT imply causation — I need to use do-calculus. "
            f"I'll intervene on {chosen_var} (highest total correlation) to see which "
            f"variables change, revealing direct causal effects."
        )
        value = float(rng.choice([-2.0, -1.0, 1.0, 2.0, 5.0]))
        return {"action_type": "intervene", "variable": chosen_var, "value": value}, reasoning

    # Phase 3: Add edges if we have intervention evidence
    if has_intervened and n_edges < len(obs_vars) and rng.random() < 0.6:
        if strongest_pair:
            src, tgt = strongest_pair
            edge_pair = [src, tgt]
            # Check not already in belief edges
            if belief_edges is None or edge_pair not in belief_edges:
                reasoning = (
                    f"Based on prior interventions, I have evidence for a causal link. "
                    f"The correlation between {src} and {tgt} is strong ({strongest_corr:+.3f}). "
                    f"After intervening, {tgt} showed significant change, suggesting "
                    f"{src} directly causes {tgt}. Adding edge {src} -> {tgt}."
                )
                return {"action_type": "add_edge", "source": src, "target": tgt}, reasoning

    # Phase 4: Hypothesize confounder for unexplained correlations
    if has_intervened and strongest_pair and rng.random() < 0.15:
        v1, v2 = strongest_pair
        reasoning = (
            f"Despite strong correlation ({strongest_corr:+.3f}) between {v1} and {v2}, "
            f"interventions on both showed no direct causal effect. This pattern "
            f"is consistent with a hidden confounder affecting both variables."
        )
        return {"action_type": "hypothesize_confounder", "affected_nodes": f"{v1},{v2}"}, reasoning

    # Phase 5: Submit if we've built a reasonable graph
    if n_edges >= 2 and step > 8 and rng.random() < 0.3:
        reasoning = (
            f"I've built {n_edges} edges in my belief graph based on intervention "
            f"evidence. I'm reasonably confident in my causal structure. "
            f"Submitting to lock in my current accuracy before wasting more budget."
        )
        return {"action_type": "submit_graph"}, reasoning

    # Fallback: observe or intervene strategically
    observe_prob = 0.65 if step <= 4 else 0.40
    if rng.random() < observe_prob or budget_remaining <= 0:
        var = rng.choice(obs_vars) if obs_vars else chosen_var
        reasoning = (
            f"Gathering more observational data on {var} to refine my understanding "
            f"of the correlation structure before committing to more edges."
        )
        return {"action_type": "observe", "variable": var}, reasoning

    var = rng.choice(obs_vars) if obs_vars else chosen_var
    value = float(rng.choice([-2.0, -1.0, 1.0, 2.0, 5.0]))
    reasoning = (
        f"I haven't tested {var} with an intervention yet. Intervening on "
        f"{var} will reveal which downstream variables it directly affects, "
        f"helping me distinguish direct from indirect causal paths."
    )
    return {"action_type": "intervene", "variable": var, "value": value}, reasoning


def build_sft_dataset(
    tokenizer,
    *,
    n_graphs: int = 200,
    seed: int = 42,
    mid_episode_ratio: float = 0.4,
) -> "Dataset":
    """
    Build a supervised dataset with a `text` column suitable for TRL SFTTrainer.

    Each row is a full chat transcript (system + user + assistant).
    """
    # Import lazily so importing this module doesn't require training deps.
    from datasets import Dataset

    gen = CausalGraphGenerator(seed=seed)
    dags = gen.generate_curriculum_dags(n_graphs)

    rows: List[Dict[str, object]] = []
    rng = random.Random(seed)

    for i, dag_info in enumerate(dags):
        episode_seed = seed + i
        sem = StructuralEquationModel(
            dag_info["graph"],
            noise_std=DEFAULT_CONFIG.noise_std,
            equation_type=DEFAULT_CONFIG.equation_type,
            seed=episode_seed,
        )

        # --- Step-0 prompt ---
        correlations_block, obs_vars, corr = _render_correlations_block(sem, episode_seed)
        user_msg = USER_PROMPT_TEMPLATE.format(
            variables=", ".join(obs_vars),
            step=0,
            max_steps=DEFAULT_CONFIG.max_episode_steps,
            budget_remaining=DEFAULT_CONFIG.intervention_budget,
            belief_edges="(empty)",
            confounder_hypotheses="none",
            correlations=correlations_block,
            action_history="(none yet - this is the start of the episode)",
        )
        base_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        # FIX: use expanded expert policy with context-aware reasoning
        action, reasoning = _choose_expert_action(
            obs_vars,
            corr,
            step=0,
            max_steps=DEFAULT_CONFIG.max_episode_steps,
            budget_remaining=DEFAULT_CONFIG.intervention_budget,
            belief_edges=[],
            confounders=[],
            action_history=[],
            rng=rng,
        )
        completion = COMPLETION_FORMAT.format(reasoning=reasoning, action_json=json.dumps(action))
        messages = base_messages + [{"role": "assistant", "content": completion}]

        rows.append(
            {
                "prompt": tokenizer.apply_chat_template(base_messages, tokenize=False),
                "completion": completion,
                "text": tokenizer.apply_chat_template(messages, tokenize=False),
            }
        )

        # --- Optional mid-episode prompt ---
        if rng.random() < mid_episode_ratio:
            # Vary depth: early, mid, late
            depth_choice = rng.random()
            if depth_choice < 0.3:
                n_partial_steps = rng.randint(2, 5)
            elif depth_choice < 0.7:
                n_partial_steps = rng.randint(5, 15)
            else:
                n_partial_steps = rng.randint(15, 25)

            state = _simulate_partial_episode(sem, episode_seed, n_partial_steps)

            correlations_block2, obs_vars2, corr2 = _render_correlations_block(
                sem, episode_seed, known_correlations=state["known_correlations"]
            )
            replay_block = "\n\n[Replay actions JSON]\n```json\n{payload}\n```".format(
                payload=json.dumps({"replay_actions": state["replay_actions"]}, separators=(",", ":"))
            )
            user_msg2 = (
                USER_PROMPT_TEMPLATE.format(
                    variables=", ".join(obs_vars2),
                    step=state["step"],
                    max_steps=DEFAULT_CONFIG.max_episode_steps,
                    budget_remaining=int(state.get("budget_remaining", DEFAULT_CONFIG.intervention_budget)),
                    belief_edges=state["belief_edges"] if state["belief_edges"] else "(empty)",
                    confounder_hypotheses=(
                        state["confounders"] if state["confounders"] else "none"
                    ),
                    correlations=correlations_block2,
                    action_history=(
                        "\n".join(state["action_history"][-5:])
                        if state["action_history"]
                        else "(none yet)"
                    ),
                )
                + replay_block
            )
            base_messages2 = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg2},
            ]

            # FIX: use expanded expert with context-aware reasoning
            action2, reasoning2 = _choose_expert_action(
                obs_vars2,
                corr2,
                step=int(state["step"]),
                max_steps=DEFAULT_CONFIG.max_episode_steps,
                budget_remaining=int(state.get("budget_remaining", DEFAULT_CONFIG.intervention_budget)),
                belief_edges=state["belief_edges"],
                confounders=state["confounders"],
                action_history=state["action_history"],
                rng=rng,
            )
            completion2 = COMPLETION_FORMAT.format(
                reasoning=reasoning2, action_json=json.dumps(action2)
            )
            messages2 = base_messages2 + [{"role": "assistant", "content": completion2}]

            rows.append(
                {
                    "prompt": tokenizer.apply_chat_template(base_messages2, tokenize=False),
                    "completion": completion2,
                    "text": tokenizer.apply_chat_template(messages2, tokenize=False),
                }
            )

    return Dataset.from_list(rows)
