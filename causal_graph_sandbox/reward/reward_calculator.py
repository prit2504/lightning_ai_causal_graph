"""
Reward shaping logic for GRPO training.
Multi-component reward: graph accuracy, efficiency, confounder detection, step costs.
"""
from typing import Dict, List, Optional
import networkx as nx
from ..utils.graph_metrics import structural_hamming_distance
from ..config import EnvironmentConfig, DEFAULT_CONFIG


class RewardCalculator:
    """Computes multi-component rewards for causal discovery episodes."""

    def __init__(self, config: Optional[EnvironmentConfig] = None):
        self.config = config or DEFAULT_CONFIG

    def compute_graph_accuracy_reward(self, shd: int, n_edges_true: int) -> float:
        """Reward based on Structural Hamming Distance.
        Perfect graph = max_accuracy_reward. Penalty per SHD unit.
        """
        reward = max(0.0, self.config.max_accuracy_reward - self.config.shd_penalty_per_unit * shd)
        return reward

    def compute_efficiency_reward(self, n_interventions: int) -> float:
        """Reward efficient discovery — fewer interventions is better."""
        return max(0.0, self.config.max_efficiency_reward - 2 * n_interventions)

    def compute_confounder_bonus(
        self, detected_confounders: List[Dict], true_has_confounder: bool
    ) -> float:
        """Reward/penalize confounder detection accuracy."""
        agent_detected = len(detected_confounders) > 0
        if true_has_confounder and agent_detected:
            return self.config.confounder_correct_bonus
        elif not true_has_confounder and agent_detected:
            return self.config.confounder_false_positive_penalty
        elif true_has_confounder and not agent_detected:
            return self.config.confounder_false_negative_penalty
        else:
            return self.config.confounder_correct_bonus * 0.5  # Correct absence

    def compute_step_reward(self, action_type: str, is_correct: Optional[bool] = None) -> float:
        """Per-step reward/cost based on action type."""
        if action_type == "observe":
            return self.config.observe_cost
        elif action_type == "intervene":
            return self.config.intervene_cost
        elif action_type in ("add_edge", "remove_edge"):
            if is_correct is True:
                return self.config.correct_edge_reward
            elif is_correct is False:
                return self.config.wrong_edge_penalty
            if action_type == "add_edge":
                return self.config.add_edge_cost
            return self.config.remove_edge_cost
        elif action_type == "submit_graph":
            return 0.0  # Terminal reward computed separately
        elif action_type == "hypothesize_confounder":
            return self.config.hypothesize_confounder_cost
        return 0.0

    def compute_cycle_penalty(self, proposed_graph: nx.DiGraph) -> float:
        """Penalize if proposed graph has cycles."""
        if not nx.is_directed_acyclic_graph(proposed_graph):
            return self.config.cycle_penalty
        return 0.0

    def compute_total_reward(
        self,
        proposed_graph: nx.DiGraph,
        ground_truth: nx.DiGraph,
        n_interventions: int,
        confounder_hypotheses: List[Dict],
        true_has_confounder: bool,
        accumulated_step_reward: float = 0.0,
        is_final: bool = False,
        action_type: Optional[str] = None,
        is_correct: Optional[bool] = None,
    ) -> float:
        """Compute total reward combining all components.

        Args:
            proposed_graph: Agent's current causal graph hypothesis.
            ground_truth: True causal graph (observed nodes only).
            n_interventions: Number of interventions used so far.
            confounder_hypotheses: Agent's confounder claims.
            true_has_confounder: Whether ground truth has confounders.
            is_final: Whether this is the terminal submission.
            action_type: Current action type (for step reward).
            is_correct: Whether current edge action was correct.

        Returns:
            Total reward (normalized to roughly [0, 1] range).
        """
        weights = self.config.reward_weights
        step_reward = 0.0
        terminal_reward = 0.0

        # Step reward (always applied)
        if action_type:
            step_reward += weights["step"] * self.compute_step_reward(action_type, is_correct)

        # Cycle penalty (always applied)
        step_reward += self.compute_cycle_penalty(proposed_graph)

        if is_final:
            # Filter ground truth to observed nodes only
            observed_nodes = [n for n in ground_truth.nodes()
                              if ground_truth.nodes[n].get("observed", True)]
            gt_observed = ground_truth.subgraph(observed_nodes).copy()

            shd = structural_hamming_distance(proposed_graph, gt_observed)
            n_true_edges = gt_observed.number_of_edges()

            accuracy = self.compute_graph_accuracy_reward(shd, n_true_edges)
            efficiency = self.compute_efficiency_reward(n_interventions)
            confounder = self.compute_confounder_bonus(
                confounder_hypotheses, true_has_confounder
            )

            terminal_reward += weights["accuracy"] * accuracy
            terminal_reward += weights["efficiency"] * efficiency
            terminal_reward += weights["confounder"] * confounder

            max_possible = (weights["accuracy"] * self.config.max_accuracy_reward +
                            weights["efficiency"] * self.config.max_efficiency_reward +
                            weights["confounder"] * self.config.confounder_correct_bonus)
            # Normalize terminal components only. Step costs are tracked separately by the environment.
            # Efficiency is already accounted for via n_interventions.
            terminal_reward = terminal_reward / max(max_possible, 1.0)
            return terminal_reward
        return step_reward
