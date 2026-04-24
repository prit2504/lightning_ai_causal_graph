"""
Graph comparison metrics: SHD, precision/recall/F1, orientation accuracy.
"""
from typing import Dict, List, Set, Tuple
import networkx as nx


def structural_hamming_distance(predicted: nx.DiGraph, ground_truth: nx.DiGraph) -> int:
    """Count edge additions, deletions, and reversals between two DAGs.

    Args:
        predicted: The agent's proposed causal graph.
        ground_truth: The true causal graph (observed edges only).

    Returns:
        Structural Hamming Distance (lower is better).
    """
    pred_edges = set(predicted.edges())
    true_edges = set(ground_truth.edges())

    # Missing edges (in truth but not in predicted)
    missing = true_edges - pred_edges
    # Extra edges (in predicted but not in truth)
    extra = pred_edges - true_edges

    # Check for reversed edges
    reversed_count = 0
    pure_missing = set()
    pure_extra = set()

    for edge in missing:
        rev = (edge[1], edge[0])
        if rev in extra:
            reversed_count += 1
        else:
            pure_missing.add(edge)

    for edge in extra:
        rev = (edge[1], edge[0])
        if rev not in missing:
            pure_extra.add(edge)

    return len(pure_missing) + len(pure_extra) + reversed_count


def edge_precision_recall_f1(
    predicted: nx.DiGraph, ground_truth: nx.DiGraph
) -> Tuple[float, float, float]:
    """Compute edge-level precision, recall, and F1 score.

    Args:
        predicted: The agent's proposed graph.
        ground_truth: The true graph.

    Returns:
        Tuple of (precision, recall, f1).
    """
    pred_edges = set(predicted.edges())
    true_edges = set(ground_truth.edges())

    if not pred_edges and not true_edges:
        return 1.0, 1.0, 1.0

    correct = pred_edges & true_edges
    precision = len(correct) / len(pred_edges) if pred_edges else 0.0
    recall = len(correct) / len(true_edges) if true_edges else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1


def orientation_accuracy(predicted: nx.DiGraph, ground_truth: nx.DiGraph) -> float:
    """Fraction of edges with correct orientation (ignoring missing/extra).

    Only considers edges where both (u,v) or (v,u) exist in both graphs.
    """
    pred_edges = set(predicted.edges())
    true_edges = set(ground_truth.edges())
    pred_undirected = {frozenset(e) for e in pred_edges}
    true_undirected = {frozenset(e) for e in true_edges}
    shared = pred_undirected & true_undirected

    if not shared:
        return 0.0

    correct = 0
    for edge_set in shared:
        nodes = tuple(edge_set)
        if len(nodes) == 2:
            a, b = nodes
            if ((a, b) in pred_edges and (a, b) in true_edges) or \
               ((b, a) in pred_edges and (b, a) in true_edges):
                correct += 1

    return correct / len(shared)


def confounder_detection_accuracy(
    predicted_confounders: List[Dict], true_has_confounder: bool
) -> float:
    """Binary accuracy: did the agent correctly identify confounder presence?

    Args:
        predicted_confounders: List of confounder hypotheses from agent.
        true_has_confounder: Whether the ground truth has hidden confounders.

    Returns:
        1.0 for correct detection, 0.0 for incorrect.
    """
    agent_claims_confounder = len(predicted_confounders) > 0
    return 1.0 if agent_claims_confounder == true_has_confounder else 0.0
