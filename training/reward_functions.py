"""
Reward functions compatible with TRL GRPOTrainer.

These rewards are grounded in the actual environment implementation by
instantiating a local CausalDiscoveryEnvironment and applying the parsed action.

VERSION 3 FIXES:
    1. REMOVED step_cost addition to shaping rewards — step_cost from the
       environment was double-penalizing actions (especially intervene, where
       intervene_cost=-1.0 made every intervention net-negative regardless of
       the shaping bonus).  Now only shaping signals drive non-terminal rewards.
    2. Softer failure penalties: -0.5 for parse/replay failures instead of -1.0.
       Reserve -1.0 only for truly invalid output (no JSON action at all).
    3. Increased submit_graph bonus from +0.15 to +0.30 to strongly incentivize
       task completion over indefinite exploration.
    4. Increased add_edge shaping from 0.20 to 0.30 — edge-building is the
       core goal of causal discovery.
    5. Increased intervene shaping from 0.1+0.25*frac to 0.15+0.35*frac —
       interventions are the most informative action.
    6. Redundant observe penalty (-0.1) when the model re-observes a variable
       already visible in the prompt's action history.
    7. Increased hypothesize_confounder shaping from 0.08 to 0.10.
    8. (Kept from v2) Redundant intervention penalty (-0.2, was -0.3).
    9. (Kept from v2) Mid-episode replay grounding.
"""

import json
import re
import zlib
from typing import Any, Dict, List, Optional, Tuple

from causal_graph_sandbox.server.causal_environment import CausalDiscoveryEnvironment


_SEED_RE = re.compile(r"Episode seed:\s*(\d+)")
_REPLAY_BLOCK_RE = re.compile(
    r"\[Replay actions JSON\]\s*```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```",
    re.DOTALL,
)
# Regex to extract prior interventions from action history text
_PRIOR_INTERVENE_RE = re.compile(
    r"intervene\(\{['\"]variable['\"]:\s*['\"](\\w+)['\"].*?['\"]value['\"]:\s*([\d.\-]+)"
)
_PRIOR_INTERVENE_SIMPLE_RE = re.compile(
    r"intervene\((\w+)=([\d.\-]+)\)"
)
# Regex to extract prior observe calls from action history text
_PRIOR_OBSERVE_RE = re.compile(
    r"observe\(?['\"]?(\w+)['\"]?\)?"
)

_ALLOWED_ACTION_TYPES = {
    "observe",
    "intervene",
    "add_edge",
    "remove_edge",
    "hypothesize_confounder",
    "submit_graph",
    "get_status",
}


def _extract_episode_seed(prompt_text: str) -> Optional[int]:
    match = _SEED_RE.search(prompt_text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _extract_json_actions(text: str) -> List[Dict[str, Any]]:
    actions: List[Dict[str, Any]] = []
    max_json_chars = 2000

    # <action>{...}</action>
    for match in re.finditer(r"<action>\s*(\{.*?\})\s*</action>", text, re.DOTALL):
        try:
            blob = match.group(1)
            if len(blob) > max_json_chars:
                continue
            obj = json.loads(blob)
            if isinstance(obj, dict):
                actions.append(obj)
        except json.JSONDecodeError:
            continue

    # fenced code blocks
    for block in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL):
        try:
            if len(block) > max_json_chars:
                continue
            obj = json.loads(block)
            if isinstance(obj, dict):
                actions.append(obj)
        except json.JSONDecodeError:
            continue

    # fallback: first dict containing action_type
    if not actions:
        for match in re.finditer(r"\{[^{}]*\}", text):
            if '"action_type"' not in match.group(0):
                continue
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    actions.append(obj)
                    break
            except json.JSONDecodeError:
                continue

    return actions


def _extract_replay_actions(prompt_text: str) -> List[Dict[str, Any]]:
    """
    Extract machine-readable replay actions from prompts.

    Expected format (inserted by training/dataset_builder.py):
      [Replay actions JSON]
      ```json
      {"replay_actions":[{"action_type":"observe","variable":"X0"}, ...]}
      ```
    """
    match = _REPLAY_BLOCK_RE.search(prompt_text)
    if not match:
        return []
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []

    if isinstance(payload, dict):
        actions = payload.get("replay_actions", [])
    else:
        actions = payload
    if not isinstance(actions, list):
        return []

    out: List[Dict[str, Any]] = []
    for item in actions:
        if isinstance(item, dict):
            out.append(item)
    return out


def _extract_prior_interventions(prompt_text: str) -> List[Tuple[str, float]]:
    """
    Extract (variable, value) pairs of prior interventions from the
    action history in the prompt, so we can detect redundant interventions.
    """
    prior: List[Tuple[str, float]] = []
    # Pattern 1: intervene({'variable': 'X0', 'value': 5.0})
    for m in _PRIOR_INTERVENE_RE.finditer(prompt_text):
        try:
            prior.append((m.group(1), float(m.group(2))))
        except (ValueError, IndexError):
            continue
    # Pattern 2: intervene(X0=5.0)
    for m in _PRIOR_INTERVENE_SIMPLE_RE.finditer(prompt_text):
        try:
            prior.append((m.group(1), float(m.group(2))))
        except (ValueError, IndexError):
            continue
    return prior


def _extract_prior_observes(prompt_text: str) -> List[str]:
    """
    Extract variable names of prior observe calls from the action history.
    """
    return list(set(m.group(1) for m in _PRIOR_OBSERVE_RE.finditer(prompt_text)))


def _normalize_action(action: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    if "action" in action and "action_type" not in action:
        action["action_type"] = action.pop("action")
    if "type" in action and "action_type" not in action:
        action["action_type"] = action.pop("type")
    action_type = action.get("action_type")
    if not isinstance(action_type, str):
        return None

    args = dict(action)
    args.pop("action_type", None)
    if "from" in args and "source" not in args:
        args["source"] = args.pop("from")
    if "to" in args and "target" not in args:
        args["target"] = args.pop("to")
    return action_type, args


def _replay_prompt_state(env: CausalDiscoveryEnvironment, prompt_text: str) -> bool:
    """
    Reconstruct the environment to the prompt's mid-episode state if available.

    If the prompt doesn't include a replay block, this is a no-op and returns True.
    """
    replay_actions = _extract_replay_actions(prompt_text)
    if not replay_actions:
        return True

    for action in replay_actions:
        normalized = _normalize_action(action)
        if normalized is None:
            return False
        action_type, args = normalized
        if action_type not in _ALLOWED_ACTION_TYPES:
            return False
        if action_type == "submit_graph":
            # Never auto-terminate during replay; ignore and stop.
            break
        result = _apply_action(env, action_type, args)
        if isinstance(result, dict) and "error" in result:
            return False
    return True


def _apply_action(
    env: CausalDiscoveryEnvironment, action_type: str, args: Dict[str, Any]
) -> Dict[str, Any]:
    """Apply an action to the environment, with robust None/type handling."""
    try:
        if action_type == "observe":
            var = args.get("variable") or ""
            return env._handle_observe(str(var))
        if action_type == "intervene":
            var = args.get("variable") or ""
            val = args.get("value")
            # Handle None, missing, or non-numeric values gracefully
            try:
                val = float(val) if val is not None else 0.0
            except (TypeError, ValueError):
                val = 0.0
            return env._handle_intervene(str(var), val)
        if action_type == "add_edge":
            src = args.get("source") or ""
            tgt = args.get("target") or ""
            return env._handle_add_edge(str(src), str(tgt))
        if action_type == "remove_edge":
            src = args.get("source") or ""
            tgt = args.get("target") or ""
            return env._handle_remove_edge(str(src), str(tgt))
        if action_type == "hypothesize_confounder":
            nodes = args.get("affected_nodes", "")
            if isinstance(nodes, str):
                node_list = [n.strip() for n in nodes.split(",") if n.strip()]
            elif isinstance(nodes, list):
                node_list = [str(n).strip() for n in nodes if str(n).strip()]
            else:
                node_list = []
            return env._handle_hypothesize_confounder(node_list)
        if action_type == "submit_graph":
            return env._handle_submit_graph()
        if action_type == "get_status":
            return env._get_episode_status()
        return {"error": f"Unknown action_type '{action_type}'"}
    except Exception as e:
        return {"error": f"Action failed: {type(e).__name__}: {e}"}


def _observe_shaping(result: Dict[str, Any]) -> float:
    """
    Return a shaping bonus for an observe action.

    Reward is proportional to the fraction of correlated pairs that exceed
    the |0.3| threshold — a meaningless observation of an isolated variable
    gets near-zero bonus, while discovering a strongly correlated pair gets
    the full 0.15.
    """
    correlations = result.get("correlations", {})
    if not isinstance(correlations, dict) or not correlations:
        return 0.01  # tiny non-zero so valid format is never penalised

    variable = result.get("variable")
    if isinstance(variable, str) and variable in correlations:
        correlations = {k: v for k, v in correlations.items() if k != variable}
    if not correlations:
        return 0.01

    n_total = len(correlations)
    n_informative = sum(
        1 for v in correlations.values()
        if isinstance(v, (int, float)) and abs(float(v)) > 0.3
    )
    return 0.02 + 0.13 * (n_informative / max(n_total, 1))


def action_schema_reward(completions: List[str], **kwargs) -> List[float]:
    """
    Independent reward: does the completion contain a single, valid tool action?

    This is intentionally separate so TRL can log it as its own column and to
    reduce reward hacking against the main grounded score.
    """
    rewards: List[float] = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        actions = _extract_json_actions(text)
        if len(actions) != 1:
            rewards.append(-1.0)
            continue

        normalized = _normalize_action(actions[0])
        if normalized is None:
            rewards.append(-1.0)
            continue

        action_type, args = normalized
        if action_type not in _ALLOWED_ACTION_TYPES:
            rewards.append(-1.0)
            continue

        # Basic abuse guard: reject extremely large string args.
        if any(isinstance(v, str) and len(v) > 100 for v in args.values()):
            rewards.append(-1.0)
            continue

        # Required arguments by action type.
        if action_type in {"observe", "intervene"} and not isinstance(
            args.get("variable"), str
        ):
            rewards.append(-1.0)
            continue
        if action_type == "intervene" and not isinstance(args.get("value", 0.0), (int, float)):
            rewards.append(-1.0)
            continue
        if action_type in {"add_edge", "remove_edge"} and (
            not isinstance(args.get("source"), str) or not isinstance(args.get("target"), str)
        ):
            rewards.append(-1.0)
            continue
        if action_type == "hypothesize_confounder" and "affected_nodes" not in args:
            rewards.append(-1.0)
            continue

        rewards.append(1.0)
    return rewards


def length_penalty_reward(
    completions: List[str],
    max_chars: int = 2000,
    **kwargs,
) -> List[float]:
    """
    Independent reward: penalize excessively long completions to keep rollouts fast.
    """
    rewards: List[float] = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        if len(text) <= max_chars:
            rewards.append(0.0)
        else:
            # Smooth penalty up to -1.0 for extremely long outputs.
            over = len(text) - max_chars
            rewards.append(max(-1.0, -over / max_chars))
    return rewards


def format_reward(completions: List[str], **kwargs) -> List[float]:
    rewards: List[float] = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        score = 0.0
        if "<thinking>" in text and "</thinking>" in text:
            score += 0.3
        if "<action>" in text and "</action>" in text:
            score += 0.3
        if _extract_json_actions(text):
            score += 0.4
        rewards.append(score)
    return rewards


def causal_discovery_reward(
    completions: List[str], prompts: List[str], **kwargs
) -> List[float]:
    """
    Grounded reward: apply the parsed tool action to a fresh env reset based on
    the prompt seed.

    Single-turn GRPO (prompt -> completion) — non-terminal actions are shaped
    using environment feedback.

    VERSION 3 CHANGES:
        - FIX 1: step_cost is NO LONGER added to shaping reward. Only shaping
          signals drive non-terminal rewards. This prevents the environment's
          action costs from overwhelming the learning signal.
        - FIX 2: Softer failure penalties (-0.5 instead of -1.0 for most errors).
        - FIX 3: submit_graph bonus increased to +0.30 (was +0.15).
        - FIX 4: add_edge shaping raised to 0.30 (was 0.20).
        - FIX 5: intervene shaping raised to 0.15+0.35*frac (was 0.1+0.25*frac).
        - FIX 6: Redundant observe penalty (-0.1).
        - FIX 7: hypothesize_confounder shaping raised to 0.10 (was 0.08).
        - FIX 8: Redundant intervention penalty softened to -0.2 (was -0.3).
    """
    rewards: List[float] = []

    for comp, prompt_text in zip(completions, prompts):
        text = comp[0]["content"] if isinstance(comp, list) else str(comp)
        seed = _extract_episode_seed(prompt_text)
        if seed is None:
            # Deterministic hash fallback when the prompt has no explicit seed marker.
            seed = int(zlib.adler32(prompt_text.encode("utf-8")) % 100000)

        env = CausalDiscoveryEnvironment()
        env.reset(seed=seed)
        if not _replay_prompt_state(env, prompt_text):
            # FIX 2: softer penalty for replay failure
            rewards.append(-0.5)
            continue

        actions = _extract_json_actions(text)
        if not actions:
            # No JSON at all — harshest penalty
            rewards.append(-1.0)
            continue
        if len(actions) != 1:
            # FIX 2: softer penalty for multi-action output
            rewards.append(-0.5)
            continue

        normalized = _normalize_action(actions[0])
        if normalized is None:
            rewards.append(-0.5)
            continue

        action_type, args = normalized
        result = _apply_action(env, action_type, args)

        if isinstance(result, dict) and "error" in result:
            # FIX 2: softer penalty for env errors (wrong variable name, etc.)
            rewards.append(-0.3)
            continue

        # Terminal: use the environment's terminal reward + submission bonus.
        if action_type == "submit_graph":
            # FIX 3: increased base bonus from +0.15 to +0.30
            raw = float(result.get("final_reward", 0.0))
            rewards.append(max(-1.0, min(1.0, raw + 0.30)))
            continue

        # ── Non-terminal: use SHAPING ONLY (no step_cost) ────────────
        # FIX 1: Removed step_cost addition. Previously:
        #   reward = shaping + step_cost  →  0.2 + (-1.0) = -0.8 for intervene
        # Now:
        #   reward = shaping  →  0.2 for intervene (positive!)
        shaping = 0.0

        if action_type == "observe":
            # FIX 6: Check for redundant observe
            var = args.get("variable", "")
            prior_observes = _extract_prior_observes(prompt_text)
            if var in prior_observes:
                shaping = -0.1  # Penalty for re-observing same variable
            else:
                shaping = _observe_shaping(result)

        elif action_type == "intervene":
            # FIX 8: Check for redundant intervention
            var = args.get("variable", "")
            val = float(args.get("value", 0.0))
            prior = _extract_prior_interventions(prompt_text)
            is_redundant = any(
                pv == var and abs(pval - val) < 0.01
                for pv, pval in prior
            )
            if is_redundant:
                # FIX 8: Softened from -0.3 to -0.2
                shaping = -0.2
            else:
                effects = result.get("effects_on_other_variables", {})
                if isinstance(effects, dict) and effects:
                    n_true = sum(
                        1 for v in effects.values() if v.get("likely_causal") is True
                    )
                    # FIX 5: raised from 0.1+0.25*frac to 0.15+0.35*frac
                    shaping = 0.15 + 0.35 * (n_true / max(len(effects), 1))
                else:
                    shaping = 0.10

        elif action_type == "add_edge":
            # FIX 4: raised from 0.20 to 0.30
            shaping = 0.30

        elif action_type == "hypothesize_confounder":
            # FIX 7: raised from 0.08 to 0.10
            shaping = 0.10

        elif action_type == "get_status":
            shaping = 0.0

        reward = max(-1.0, min(1.0, shaping))
        rewards.append(reward)

    return rewards


def combined_reward(
    completions: List[str], prompts: List[str], **kwargs
) -> List[float]:
    fmt = format_reward(completions, **kwargs)
    schema = action_schema_reward(completions, **kwargs)
    length = length_penalty_reward(completions, **kwargs)
    disc = causal_discovery_reward(completions, prompts=prompts, **kwargs)
    return [
        (0.20 * f) + (0.65 * d) + (0.10 * s) + (0.05 * l)
        for f, d, s, l in zip(fmt, disc, schema, length)
    ]


# Recommended: pass these as separate reward functions to GRPOTrainer so TRL logs
# each column independently (helps detect reward hacking).
DEFAULT_REWARD_FUNCS = [
    format_reward,
    action_schema_reward,
    length_penalty_reward,
    causal_discovery_reward,
]
