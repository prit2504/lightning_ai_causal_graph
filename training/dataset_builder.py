"""
Builds a GRPO training dataset from generated causal graphs.

The output dataset contains a `prompt` column with fully rendered chat text from
`tokenizer.apply_chat_template(..., tokenize=False)`, which is what TRL expects.

FIXES APPLIED (v2):
    1. Mid-episode simulation now uses an EXPERT POLICY that calls observe,
       intervene, add_edge, hypothesize_confounder — not just random
       observe/intervene.  This means mid-episode prompts now show realistic
       action histories with partially-built belief graphs, matching what the
       model sees during multi-step evaluation.
    2. Correlation data is generated using DEFAULT_CONFIG.n_observational_samples
       (100) instead of a hardcoded 50, so the correlations in the prompt match
       the ones the reward function's environment produces.
    3. Budget estimation fallback uses actual intervention count from simulation
       instead of the crude `step // 2` heuristic.
    4. Episode seed is always embedded so causal_discovery_reward can reconstruct
       the correct environment.
"""

import json
import random
from typing import Dict, List, Optional, Tuple

from datasets import Dataset

from causal_graph_sandbox.config import DEFAULT_CONFIG
from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel
from causal_graph_sandbox.server.causal_environment import CausalDiscoveryEnvironment
from causal_graph_sandbox.config import EnvironmentConfig
from training.prompt_template import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def build_prompt_messages(
    dag_info: Dict,
    sem: StructuralEquationModel,
    episode_seed: int,
    step: int = 0,
    budget_remaining: Optional[int] = None,
    belief_edges: Optional[List] = None,
    confounder_hypotheses: Optional[List] = None,
    action_history: Optional[List[str]] = None,
    replay_actions: Optional[List[Dict]] = None,
    known_correlations: Optional[Dict] = None,
) -> list:
    # FIX 2: use config sample count (100) instead of hardcoded 50
    obs_data = sem.generate_observational_data(DEFAULT_CONFIG.n_observational_samples)
    corr = sem.get_correlation_matrix(obs_data)
    obs_vars = sem.get_observed_variables()

    corr_lines = []
    for i, v1 in enumerate(obs_vars):
        for v2 in obs_vars[i + 1:]:
            c = float(corr.loc[v1, v2])
            corr_lines.append(f"  {v1} <-> {v2}: {c:+.3f}")

    # Always embed the episode seed so reward_functions.py can
    # reconstruct the correct CausalDiscoveryEnvironment for this prompt.
    correlations_block = "Episode seed: {seed}\n{corrs}".format(
        seed=episode_seed,
        corrs="\n".join(corr_lines),
    )

    # For mid-episode prompts, overlay any known (observed) correlations on top
    # of the initial correlation block so the state looks realistic.
    if known_correlations:
        extra = "\n".join(
            f"  {a} <-> {b}: {c:+.3f}" for (a, b), c in known_correlations.items()
        )
        correlations_block += "\n[Observed so far]\n" + extra

    replay_block = ""
    if replay_actions:
        # Machine-readable replay log so reward_functions.py can deterministically
        # reconstruct mid-episode state for grounded rewards.
        replay_block = "\n\n[Replay actions JSON]\n```json\n{payload}\n```".format(
            payload=json.dumps({"replay_actions": replay_actions}, separators=(",", ":"))
        )

    # FIX 3: use actual budget from simulation, not heuristic
    if budget_remaining is None:
        budget_remaining = DEFAULT_CONFIG.intervention_budget

    user_msg = USER_PROMPT_TEMPLATE.format(
        variables=", ".join(obs_vars),
        step=step,
        max_steps=DEFAULT_CONFIG.max_episode_steps,
        budget_remaining=budget_remaining,
        belief_edges=belief_edges if belief_edges else "(empty)",
        confounder_hypotheses=confounder_hypotheses if confounder_hypotheses else "none",
        correlations=correlations_block,
        action_history=(
            "\n".join(action_history[-5:]) if action_history
            else "(none yet - this is the start of the episode)"
        ),
    ) + replay_block

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


# ---------------------------------------------------------------------------
# Expert policy for mid-episode simulation (FIX 1)
# ---------------------------------------------------------------------------

def _expert_pick_action(
    obs_vars: List[str],
    env: CausalDiscoveryEnvironment,
    known_correlations: Dict[Tuple[str, str], float],
    intervention_results: Dict[str, Dict],
    belief_edges: List[Tuple[str, str]],
    step: int,
    budget_remaining: int,
    rng: random.Random,
) -> Dict:
    """
    Simple expert policy that follows a sensible causal discovery strategy:
      1. Observe variables to discover correlations (early steps)
      2. Intervene on high-correlation variables to test causation
      3. Add edges when intervention evidence is strong
      4. Hypothesize confounder when high correlation but no causal effect
    """
    # Hard stop: submit if budget is low or near max steps
    if budget_remaining <= 2 or step >= DEFAULT_CONFIG.max_episode_steps - 2:
        return {"action_type": "submit_graph"}

    # Phase 1: Observe if we have few correlations
    observed_vars = set()
    for (a, b) in known_correlations:
        observed_vars.add(a)
        observed_vars.add(b)

    unobserved = [v for v in obs_vars if v not in observed_vars]
    if unobserved and step <= 3:
        var = rng.choice(unobserved)
        return {"action_type": "observe", "variable": var}

    # Phase 2: Intervene on variables involved in strong correlations
    # that haven't been intervened on yet
    intervened_vars = set(intervention_results.keys())
    strong_corr_vars = set()
    for (a, b), c in known_correlations.items():
        if abs(c) > 0.3:
            strong_corr_vars.add(a)
            strong_corr_vars.add(b)

    un_intervened = [v for v in strong_corr_vars if v not in intervened_vars and v in obs_vars]
    if un_intervened and budget_remaining > 3:
        var = rng.choice(un_intervened)
        value = rng.choice([-2.0, -1.0, 1.0, 2.0, 5.0])
        return {"action_type": "intervene", "variable": var, "value": value}

    # Phase 3: Add edges based on intervention evidence
    belief_edge_set = set(belief_edges)
    for src, effects in intervention_results.items():
        for tgt, info in effects.items():
            if info.get("likely_causal") and (src, tgt) not in belief_edge_set:
                # Check it wouldn't create a cycle
                if (tgt, src) not in belief_edge_set:
                    return {"action_type": "add_edge", "source": src, "target": tgt}

    # Phase 4: Hypothesize confounder for high corr but no causal link
    for (a, b), c in known_correlations.items():
        if abs(c) > 0.5:
            a_intervened = a in intervention_results
            b_intervened = b in intervention_results
            if a_intervened and b_intervened:
                a_caused_b = intervention_results.get(a, {}).get(b, {}).get("likely_causal", False)
                b_caused_a = intervention_results.get(b, {}).get(a, {}).get("likely_causal", False)
                if not a_caused_b and not b_caused_a:
                    # Strong correlation, no causal link → possible confounder
                    if rng.random() < 0.5:
                        return {"action_type": "hypothesize_confounder", "affected_nodes": f"{a},{b}"}

    # Phase 5: Observe remaining variables for more info
    if rng.random() < 0.3 and obs_vars:
        var = rng.choice(obs_vars)
        return {"action_type": "observe", "variable": var}

    # Default: submit graph
    return {"action_type": "submit_graph"}


def _simulate_partial_episode(
    sem: StructuralEquationModel,
    episode_seed: int,
    n_steps: int,
) -> Dict:
    """
    FIX 1: Run n_steps of EXPERT actions (not random) and return the resulting
    environment state with a realistic partially-built belief graph.
    """
    env = CausalDiscoveryEnvironment(EnvironmentConfig(
        intervention_budget=DEFAULT_CONFIG.intervention_budget,
        max_episode_steps=DEFAULT_CONFIG.max_episode_steps,
    ))
    env.reset(seed=episode_seed)

    obs_vars = sem.get_observed_variables()
    known_correlations: Dict[Tuple[str, str], float] = {}
    intervention_results: Dict[str, Dict] = {}
    action_history: List[str] = []
    replay_actions: List[Dict] = []
    belief_edges: List[Tuple[str, str]] = []
    confounders: List = []

    rng = random.Random(episode_seed + 9999)
    budget_remaining = DEFAULT_CONFIG.intervention_budget

    for step in range(1, n_steps + 1):
        action = _expert_pick_action(
            obs_vars, env, known_correlations, intervention_results,
            belief_edges, step, budget_remaining, rng,
        )
        action_type = action["action_type"]

        if action_type == "observe":
            var = action["variable"]
            result = env._handle_observe(var)
            replay_actions.append({"action_type": "observe", "variable": var})
            corrs = result.get("correlations", {})
            for other, cv in corrs.items():
                if other != var:
                    try:
                        a, b = sorted((var, other))
                        known_correlations[(a, b)] = float(cv)
                    except (TypeError, ValueError):
                        pass
            action_history.append(
                f"Step {step}: observe('{var}') -> corrs with "
                f"{', '.join(f'{k}={v:+.3f}' for k, v in corrs.items() if k != var)}"
            )

        elif action_type == "intervene":
            var = action["variable"]
            value = action["value"]
            result = env._handle_intervene(var, value)
            replay_actions.append({"action_type": "intervene", "variable": var, "value": value})
            budget_remaining = result.get("budget_remaining", budget_remaining - 1)
            effects = result.get("effects_on_other_variables", {})
            intervention_results[var] = effects
            causal_targets = [k for k, v in effects.items() if v.get("likely_causal")]
            action_history.append(
                f"Step {step}: intervene({var}={value}) -> "
                f"likely causes: {causal_targets if causal_targets else 'none'}"
            )

        elif action_type == "add_edge":
            src = action["source"]
            tgt = action["target"]
            result = env._handle_add_edge(src, tgt)
            replay_actions.append({"action_type": "add_edge", "source": src, "target": tgt})
            if "error" not in result:
                belief_edges.append((src, tgt))
                action_history.append(f"Step {step}: add_edge({src} -> {tgt}) -> added")
            else:
                action_history.append(f"Step {step}: add_edge({src} -> {tgt}) -> rejected (cycle)")

        elif action_type == "hypothesize_confounder":
            nodes_str = action["affected_nodes"]
            node_list = [n.strip() for n in nodes_str.split(",") if n.strip()]
            result = env._handle_hypothesize_confounder(node_list)
            replay_actions.append({"action_type": "hypothesize_confounder", "affected_nodes": nodes_str})
            confounders.append({"affected_nodes": node_list})
            action_history.append(f"Step {step}: hypothesize_confounder({node_list})")

        elif action_type == "submit_graph":
            # Don't actually submit — just stop simulation
            break

        status = env._get_episode_status()
        if status.get("done", False):
            break

    status = env._get_episode_status()
    return {
        "belief_edges": [list(e) for e in belief_edges],
        "confounders": confounders,
        "action_history": action_history,
        "replay_actions": replay_actions,
        "known_correlations": known_correlations,
        "step": int(status.get("steps_taken", len(replay_actions))),
        "budget_remaining": int(status.get("budget_remaining", budget_remaining)),
    }


def build_training_dataset(
    tokenizer,
    n_graphs: int = 1000,
    seed: int = 42,
    mid_episode_ratio: float = 0.4,
) -> Dataset:
    """
    Build a GRPO training dataset.

    Each row is a fully rendered prompt string.  With mid_episode_ratio > 0,
    a fraction of rows represent mid-episode states (partial action histories,
    non-empty belief graphs) so the model trains on the kinds of states it
    will face during multi-step evaluation.
    """
    gen = CausalGraphGenerator(seed=seed)
    dags = gen.generate_curriculum_dags(n_graphs)

    rows = []
    rng = random.Random(seed)

    for i, dag_info in enumerate(dags):
        episode_seed = seed + i
        sem = StructuralEquationModel(
            dag_info["graph"],
            noise_std=DEFAULT_CONFIG.noise_std,
            equation_type=DEFAULT_CONFIG.equation_type,
            seed=episode_seed,
        )

        # --- Initial-state prompt (always included) ---
        messages = build_prompt_messages(dag_info, sem, episode_seed=episode_seed, step=0)
        rows.append({"prompt": tokenizer.apply_chat_template(messages, tokenize=False)})

        # Optionally add a mid-episode prompt for the same graph.
        if rng.random() < mid_episode_ratio:
            # Vary the depth: some early (2-5 steps), some mid (5-15), some late (15-25)
            depth_choice = rng.random()
            if depth_choice < 0.3:
                n_partial_steps = rng.randint(2, 5)
            elif depth_choice < 0.7:
                n_partial_steps = rng.randint(5, 15)
            else:
                n_partial_steps = rng.randint(15, 25)

            state = _simulate_partial_episode(sem, episode_seed, n_partial_steps)
            mid_messages = build_prompt_messages(
                dag_info,
                sem,
                episode_seed=episode_seed,
                step=state["step"],
                budget_remaining=state.get("budget_remaining"),
                belief_edges=state["belief_edges"],
                confounder_hypotheses=state["confounders"],
                action_history=state["action_history"],
                replay_actions=state["replay_actions"],
                known_correlations=state["known_correlations"],
            )
            rows.append({
                "prompt": tokenizer.apply_chat_template(mid_messages, tokenize=False)
            })

    return Dataset.from_list(rows)


def save_dataset(dataset: Dataset, path: str = "causal_discovery_dataset"):
    dataset.save_to_disk(path)
    print(f"Saved {len(dataset)} training prompts to {path}")


if __name__ == "__main__":
    raise SystemExit(
        "Use build_training_dataset(tokenizer, ...) from a training script or notebook."
    )
