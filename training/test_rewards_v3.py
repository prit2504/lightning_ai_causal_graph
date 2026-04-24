"""Quick smoke test to verify reward function fixes (v3)."""
import sys
sys.path.insert(0, ".")

from training.reward_functions import (
    combined_reward, _extract_json_actions, DEFAULT_REWARD_FUNCS,
    causal_discovery_reward, format_reward, action_schema_reward,
    length_penalty_reward,
)

test_completions = [
    [{"content": '<thinking>I should intervene on X0.</thinking><action>{"action_type": "intervene", "variable": "X0", "value": 5.0}</action>'}],
    [{"content": "I think X0 causes X1."}],
    [{"content": '<action>{"action_type": "observe", "variable": "X0"}</action>'}],
    [{"content": '<thinking>Time to submit.</thinking><action>{"action_type": "submit_graph"}</action>'}],
    [{"content": '<action>{"action_type": "add_edge", "source": "X0", "target": "X1"}</action>'}],
    [{"content": '<action>{"action_type": "hypothesize_confounder", "affected_nodes": "X0,X1"}</action>'}],
]
dummy_prompts = ["Episode seed: 42\n"] * 6

print("=== Individual reward functions ===")
fr = format_reward(test_completions)
print(f"format_reward:    {fr}")
sr = action_schema_reward(test_completions)
print(f"schema_reward:    {sr}")
lr = length_penalty_reward(test_completions)
print(f"length_reward:    {lr}")
cr = causal_discovery_reward(test_completions, prompts=dummy_prompts)
print(f"causal_reward:    {cr}")

labels = ["intervene", "invalid", "observe", "submit", "add_edge", "hypothesize"]
print(f"\nAction labels: {labels}")

print("\n=== v3 FIX VERIFICATION ===")
print(f"  intervene     = {cr[0]:+.3f}  (was -0.80, should be +0.15 to +0.50)")
print(f"  invalid       = {cr[1]:+.3f}  (should be -1.00, no JSON)")
print(f"  observe       = {cr[2]:+.3f}  (should be +0.02 to +0.15)")
print(f"  submit_graph  = {cr[3]:+.3f}  (should include +0.30 bonus)")
print(f"  add_edge      = {cr[4]:+.3f}  (should be +0.30)")
print(f"  hypothesize   = {cr[5]:+.3f}  (should be +0.10)")

# Verify the critical fix
all_ok = True
if cr[0] <= 0:
    print("\n❌ FAIL: intervene reward is still negative!")
    all_ok = False
if cr[4] <= 0:
    print("\n❌ FAIL: add_edge reward is still negative!")
    all_ok = False
if cr[1] >= 0:
    print("\n❌ FAIL: invalid output should be negative!")
    all_ok = False

if all_ok:
    print("\n✅ All v3 reward fixes verified!")
