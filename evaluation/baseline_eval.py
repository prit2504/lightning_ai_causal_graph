"""
Baseline evaluation: test untrained model on held-out graphs.
"""
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import networkx as nx

from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel
from causal_graph_sandbox.config import DEFAULT_CONFIG
from metrics import evaluate_episode


def run_random_agent(dag_info, sem, config=DEFAULT_CONFIG):
    """Simulate a random/greedy baseline agent."""
    obs_vars = sem.get_observed_variables()
    proposed = nx.DiGraph()
    proposed.add_nodes_from(obs_vars)
    rng = np.random.RandomState(42)
    n_interventions = 0

    # Random strategy: observe correlations, add edges based on correlation threshold
    obs_data = sem.generate_observational_data(100)
    corr = sem.get_correlation_matrix(obs_data)

    for i, v1 in enumerate(obs_vars):
        for v2 in obs_vars[i + 1:]:
            if abs(corr.loc[v1, v2]) > 0.3:
                # Random direction
                if rng.random() < 0.5:
                    proposed.add_edge(v1, v2)
                else:
                    proposed.add_edge(v2, v1)

    # Fix cycles
    while not nx.is_directed_acyclic_graph(proposed):
        try:
            cycle = nx.find_cycle(proposed)
            proposed.remove_edge(*cycle[-1][:2])
        except nx.NetworkXNoCycle:
            break

    return proposed, n_interventions, []


def run_baseline_evaluation(n_graphs=50, seed=123):
    """Run baseline evaluation on held-out graphs."""
    gen = CausalGraphGenerator(seed=seed)
    dags = gen.generate_curriculum_dags(n_graphs)
    results = []

    for i, dag_info in enumerate(dags):
        sem = StructuralEquationModel(
            dag_info["graph"], seed=seed + i,
            noise_std=DEFAULT_CONFIG.noise_std,
            equation_type=DEFAULT_CONFIG.equation_type,
        )
        proposed, n_int, conf_hyp = run_random_agent(dag_info, sem)
        has_conf = dag_info["has_confounder"]

        metrics = evaluate_episode(proposed, dag_info["graph"], n_int, conf_hyp, has_conf)
        results.append(metrics)

    # Aggregate
    agg = {}
    for key in results[0]:
        vals = [r[key] for r in results if isinstance(r[key], (int, float, bool))]
        agg[f"{key}_mean"] = float(np.mean(vals))
        agg[f"{key}_std"] = float(np.std(vals))

    print("=== Baseline Evaluation Results ===")
    for k, v in agg.items():
        if k.endswith("_mean"):
            name = k.replace("_mean", "")
            print(f"  {name}: {v:.3f} ± {agg.get(k.replace('_mean', '_std'), 0):.3f}")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/baseline_metrics.json", "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\nSaved to outputs/baseline_metrics.json")
    return agg


if __name__ == "__main__":
    run_baseline_evaluation()
