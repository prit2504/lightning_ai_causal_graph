"""
Evaluation metrics for causal discovery performance.
"""
from typing import Dict, List, Tuple
import networkx as nx
import numpy as np

from causal_graph_sandbox.utils.graph_metrics import (
    structural_hamming_distance,
    edge_precision_recall_f1,
    orientation_accuracy,
    confounder_detection_accuracy,
)


def evaluate_episode(
    proposed_graph: nx.DiGraph,
    ground_truth: nx.DiGraph,
    n_interventions: int,
    confounder_hypotheses: List[Dict],
    true_has_confounder: bool,
) -> Dict:
    """Compute all metrics for a single episode."""
    # Filter to observed nodes
    obs_nodes = [n for n in ground_truth.nodes()
                 if ground_truth.nodes[n].get("observed", True)]
    gt_obs = ground_truth.subgraph(obs_nodes).copy()

    shd = structural_hamming_distance(proposed_graph, gt_obs)
    p, r, f1 = edge_precision_recall_f1(proposed_graph, gt_obs)
    orient_acc = orientation_accuracy(proposed_graph, gt_obs)
    conf_acc = confounder_detection_accuracy(confounder_hypotheses, true_has_confounder)

    complexity = gt_obs.number_of_edges()
    efficiency = n_interventions / max(complexity, 1)

    return {
        "shd": shd,
        "precision": p,
        "recall": r,
        "f1": f1,
        "orientation_accuracy": orient_acc,
        "confounder_accuracy": conf_acc,
        "n_interventions": n_interventions,
        "graph_complexity": complexity,
        "intervention_efficiency": efficiency,
        "success": shd <= 2,
    }


def generate_report(baseline: Dict, trained: Dict) -> str:
    """Generate markdown comparison report."""
    lines = [
        "# Causal Graph Sandbox — Evaluation Report\n",
        "## Baseline vs Trained Model Comparison\n",
        "| Metric | Baseline | Trained | Δ |",
        "|--------|----------|---------|---|",
    ]
    for key in baseline:
        if key.endswith("_mean"):
            name = key.replace("_mean", "").replace("_", " ").title()
            b, t = baseline[key], trained.get(key, 0)
            delta = t - b
            lines.append(f"| {name} | {b:.3f} | {t:.3f} | {delta:+.3f} |")
    lines.append("\n## Key Findings\n")
    shd_imp = baseline.get("shd_mean", 0) - trained.get("shd_mean", 0)
    f1_imp = trained.get("f1_mean", 0) - baseline.get("f1_mean", 0)
    lines.append(f"- SHD improved by **{shd_imp:.1f}** (lower is better)")
    lines.append(f"- F1 score improved by **{f1_imp:.3f}**")
    return "\n".join(lines)
