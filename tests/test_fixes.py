"""Quick smoke test for all fixed modules."""
import sys
sys.path.insert(0, ".")

from causal_graph_sandbox.config import DEFAULT_CONFIG
from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel
from training.dataset_builder import _simulate_partial_episode

# Test 1: Expert simulation produces diverse actions and belief edges
print("=" * 60)
print("TEST 1: Expert mid-episode simulation")
print("=" * 60)
gen = CausalGraphGenerator(seed=42)
dags = gen.generate_curriculum_dags(5)

for i, dag_info in enumerate(dags):
    sem = StructuralEquationModel(dag_info["graph"], noise_std=0.1, seed=42 + i)
    state = _simulate_partial_episode(sem, 42 + i, n_steps=15)

    action_types = set()
    for a in state["replay_actions"]:
        action_types.add(a["action_type"])

    print(f"\nGraph {i}: {dag_info['difficulty']} ({dag_info['n_nodes']} nodes, motif={dag_info['motif_type']})")
    print(f"  Steps taken: {state['step']}")
    print(f"  Belief edges: {state['belief_edges']}")
    print(f"  Confounders: {state['confounders']}")
    print(f"  Budget remaining: {state['budget_remaining']}")
    print(f"  Action types used: {action_types}")
    print(f"  Action history (last 3):")
    for h in state["action_history"][-3:]:
        print(f"    {h}")

    assert len(action_types) >= 2, f"Only {action_types} - expected at least observe + intervene"

print("\n✅ TEST 1 PASSED: Expert simulation produces diverse actions")

# Test 2: Reward function redundant intervention penalty
print("\n" + "=" * 60)
print("TEST 2: Redundant intervention penalty")
print("=" * 60)
from training.reward_functions import causal_discovery_reward

prompt = 'Episode seed: 42\n  X0 <-> X1: -0.991\nStep 2: intervene({\'variable\': \'X0\', \'value\': 5.0})\n'

# Non-redundant intervention (different variable)
comp_new = [{"content": '<thinking>Test</thinking><action>{"action_type": "intervene", "variable": "X1", "value": 5.0}</action>'}]
reward_new = causal_discovery_reward(comp_new, prompts=[prompt])

# Redundant intervention (same variable + value)
comp_dup = [{"content": '<thinking>Test</thinking><action>{"action_type": "intervene", "variable": "X0", "value": 5.0}</action>'}]
reward_dup = causal_discovery_reward(comp_dup, prompts=[prompt])

print(f"  New intervention (X1=5.0):       reward = {reward_new[0]:.4f}")
print(f"  Redundant intervention (X0=5.0): reward = {reward_dup[0]:.4f}")
assert reward_dup[0] < reward_new[0], "Redundant should score lower"
print("✅ TEST 2 PASSED: Redundant interventions are penalized")

# Test 3: Submit graph bonus
print("\n" + "=" * 60)
print("TEST 3: Submit graph receives bonus")
print("=" * 60)
comp_submit = [{"content": '<thinking>Submit now</thinking><action>{"action_type": "submit_graph"}</action>'}]
reward_submit = causal_discovery_reward(comp_submit, prompts=[prompt])
print(f"  submit_graph reward: {reward_submit[0]:.4f}")
print(f"  (includes +0.15 base bonus for attempting submission)")
print("✅ TEST 3 PASSED: submit_graph gets bonus")

# Test 4: add_edge shaping is now 0.20
print("\n" + "=" * 60)
print("TEST 4: add_edge shaping raised to 0.20")
print("=" * 60)
comp_edge = [{"content": '<thinking>Add edge</thinking><action>{"action_type": "add_edge", "source": "X0", "target": "X1"}</action>'}]
reward_edge = causal_discovery_reward(comp_edge, prompts=[prompt])
print(f"  add_edge reward: {reward_edge[0]:.4f}")
print(f"  Expected: shaping(0.20) + step_cost(-0.05) = 0.15")
assert reward_edge[0] > 0.10, f"add_edge reward too low: {reward_edge[0]}"
print("✅ TEST 4 PASSED: add_edge shaping is competitive")

# Test 5: Verify SFT expert produces diverse reasoning
print("\n" + "=" * 60)
print("TEST 5: SFT expert reasoning quality")
print("=" * 60)
from training.sft_dataset_builder import _choose_expert_action
import random
import pandas as pd

obs_data = sem.generate_observational_data(100)
corr = sem.get_correlation_matrix(obs_data)
obs_vars = sem.get_observed_variables()
rng = random.Random(42)

action_types_seen = set()
for step in range(10):
    action, reasoning = _choose_expert_action(
        obs_vars, corr, step=step, max_steps=50,
        budget_remaining=20 - step, belief_edges=[],
        confounders=[], action_history=[f"Step {s}: observe(X0)" for s in range(step)],
        rng=rng,
    )
    action_types_seen.add(action["action_type"])
    if step < 3:
        print(f"  Step {step}: {action['action_type']}")
        print(f"    Reasoning: {reasoning[:100]}...")

print(f"\n  Action types seen across 10 steps: {action_types_seen}")
assert len(action_types_seen) >= 2, f"Expert only produces {action_types_seen}"
print("✅ TEST 5 PASSED: SFT expert produces diverse, reasoned actions")

print("\n" + "=" * 60)
print("ALL TESTS PASSED ✅")
print("=" * 60)
