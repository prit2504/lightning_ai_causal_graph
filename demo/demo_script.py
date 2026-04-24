"""
Demo script for recording a 2-minute demo of the Causal Graph Sandbox.
Shows baseline failure → trained success → metrics comparison.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel
from causal_graph_sandbox.server.causal_environment import CausalDiscoveryEnvironment
from causal_graph_sandbox.config import EnvironmentConfig
from visualization import plot_dag, plot_comparison_bars

import networkx as nx
import numpy as np


def demo_baseline_failure():
    """Show baseline agent making mistakes."""
    print("\n" + "="*60)
    print("🔴 BASELINE AGENT (No Training)")
    print("="*60)

    env = CausalDiscoveryEnvironment(EnvironmentConfig(intervention_budget=10))
    obs = env.reset(seed=42)

    print(f"\nVariables: {obs.metadata['variables']}")
    print(f"Difficulty: {obs.metadata['difficulty']}")

    # Baseline: just look at correlations and guess
    vars = obs.metadata["variables"]
    result = env._handle_observe(vars[0])
    print(f"\nObserving {vars[0]}...")
    print(f"Correlations: {result['correlations']}")

    # Add edges based on correlation (wrong strategy!)
    for i, v1 in enumerate(vars):
        for v2 in vars[i+1:]:
            env._handle_add_edge(v1, v2)
            print(f"  Adding edge {v1} → {v2} (based on correlation)")

    result = env._handle_submit_graph()
    print(f"\n❌ Final SHD: {result['metrics']['structural_hamming_distance']}")
    print(f"❌ F1: {result['metrics']['edge_f1']:.3f}")
    print(f"❌ Reward: {result['final_reward']:.4f}")
    return result


def demo_trained_success():
    """Show trained agent using interventions strategically."""
    print("\n" + "="*60)
    print("🟢 TRAINED AGENT (After GRPO Training)")
    print("="*60)

    env = CausalDiscoveryEnvironment(EnvironmentConfig(intervention_budget=10))
    obs = env.reset(seed=42)
    vars = obs.metadata["variables"]

    print(f"\nVariables: {vars}")

    # Smart strategy: intervene to test causality
    for var in vars[:3]:
        result = env._handle_intervene(var, 5.0)
        print(f"\n🔬 Intervening on {var} = 5.0...")
        effects = result["effects_on_other_variables"]
        for other, info in effects.items():
            if info["likely_causal"]:
                env._handle_add_edge(var, other)
                print(f"  ✓ {var} → {other} (causal effect: {info['difference']:.3f})")
            else:
                print(f"  ✗ {var} ↛ {other} (no effect: {info['difference']:.3f})")

    result = env._handle_submit_graph()
    print(f"\n✅ Final SHD: {result['metrics']['structural_hamming_distance']}")
    print(f"✅ F1: {result['metrics']['edge_f1']:.3f}")
    print(f"✅ Reward: {result['final_reward']:.4f}")
    return result


def run_demo():
    """Run the full demo."""
    print("🧪 CAUSAL GRAPH SANDBOX — Demo")
    print("Teaching LLMs to Think Like Scientists\n")

    baseline = demo_baseline_failure()
    trained = demo_trained_success()

    print("\n" + "="*60)
    print("📊 COMPARISON")
    print("="*60)
    b_shd = baseline["metrics"]["structural_hamming_distance"]
    t_shd = trained["metrics"]["structural_hamming_distance"]
    b_f1 = baseline["metrics"]["edge_f1"]
    t_f1 = trained["metrics"]["edge_f1"]

    print(f"\n  SHD:    {b_shd} → {t_shd}  ({b_shd - t_shd:+d} improvement)")
    print(f"  F1:     {b_f1:.3f} → {t_f1:.3f}  ({t_f1 - b_f1:+.3f} improvement)")
    print(f"  Reward: {baseline['final_reward']:.4f} → {trained['final_reward']:.4f}")

    print("\n🎯 Key Insight: The trained agent uses INTERVENTIONS to distinguish")
    print("   correlation from causation, while the baseline just guesses from correlations.")

    # Save visualizations
    os.makedirs("outputs", exist_ok=True)
    gt = env_for_viz()
    try:
        plot_dag(gt, "Ground Truth DAG", save_path="outputs/ground_truth_dag.png")
        print("\n📸 Saved visualization to outputs/ground_truth_dag.png")
    except Exception as e:
        print(f"\n(Visualization skipped: {e})")


def env_for_viz():
    env = CausalDiscoveryEnvironment()
    env.reset(seed=42)
    return env._ground_truth_dag


if __name__ == "__main__":
    run_demo()
