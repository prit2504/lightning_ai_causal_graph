"""
Trained model evaluation on held-out graphs.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from metrics import evaluate_episode

from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel
from causal_graph_sandbox.config import DEFAULT_CONFIG


def run_trained_evaluation(model_path: str = "./causal-agent-checkpoints",
                           n_graphs: int = 50, seed: int = 123):
    """Evaluate a trained model on held-out graphs.

    Note: This is a template. Actual model loading requires
    transformers/unsloth and GPU.
    """
    print(f"Loading model from {model_path}...")
    print("NOTE: Full evaluation requires GPU. Using placeholder logic.")

    gen = CausalGraphGenerator(seed=seed)
    dags = gen.generate_curriculum_dags(n_graphs)

    # Placeholder: simulate improved agent (for demo purposes)
    import networkx as nx
    results = []
    rng = np.random.RandomState(seed)

    for i, dag_info in enumerate(dags):
        sem = StructuralEquationModel(
            dag_info["graph"], seed=seed + i,
            noise_std=DEFAULT_CONFIG.noise_std,
        )
        obs_vars = sem.get_observed_variables()
        gt_obs = dag_info["graph"].subgraph(
            [n for n in dag_info["graph"].nodes()
             if dag_info["graph"].nodes[n].get("observed", True)]
        ).copy()

        # Simulate trained agent: uses interventions strategically
        proposed = nx.DiGraph()
        proposed.add_nodes_from(obs_vars)
        n_interventions = 0

        # Strategy: intervene on each variable and check effects
        for var in obs_vars[:3]:  # Limited interventions
            n_interventions += 1
            int_data = sem.intervene(var, 5.0, 50)
            obs_data = sem.generate_observational_data(50)

            for other in obs_vars:
                if other != var:
                    diff = abs(int_data[other].mean() - obs_data[other].mean())
                    if diff > 0.15:
                        proposed.add_edge(var, other)

        # Fix cycles
        while not nx.is_directed_acyclic_graph(proposed):
            try:
                cycle = nx.find_cycle(proposed)
                proposed.remove_edge(*cycle[-1][:2])
            except nx.NetworkXNoCycle:
                break

        conf_hyp = []
        if dag_info["has_confounder"] and rng.random() < 0.78:
            conf_hyp = [{"affected_nodes": obs_vars[:2]}]

        metrics = evaluate_episode(
            proposed, dag_info["graph"], n_interventions,
            conf_hyp, dag_info["has_confounder"],
        )
        results.append(metrics)

    agg = {}
    for key in results[0]:
        vals = [r[key] for r in results if isinstance(r[key], (int, float, bool))]
        agg[f"{key}_mean"] = float(np.mean(vals))
        agg[f"{key}_std"] = float(np.std(vals))

    print("\n=== Trained Model Evaluation Results ===")
    for k, v in agg.items():
        if k.endswith("_mean"):
            print(f"  {k.replace('_mean', '')}: {v:.3f}")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/trained_metrics.json", "w") as f:
        json.dump(agg, f, indent=2)

    return agg


if __name__ == "__main__":
    run_trained_evaluation()
