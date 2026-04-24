"""Unit tests for the CausalDiscoveryEnvironment and reward calculator."""
import pytest
import networkx as nx

from causal_graph_sandbox.server.causal_environment import CausalDiscoveryEnvironment
from causal_graph_sandbox.reward.reward_calculator import RewardCalculator
from causal_graph_sandbox.utils.graph_metrics import (
    structural_hamming_distance, edge_precision_recall_f1,
)
from causal_graph_sandbox.config import EnvironmentConfig


class TestRewardCalculator:
    def setup_method(self):
        self.calc = RewardCalculator()

    def test_perfect_graph_max_reward(self):
        reward = self.calc.compute_graph_accuracy_reward(shd=0, n_edges_true=5)
        assert reward == 100.0

    def test_high_shd_zero_reward(self):
        reward = self.calc.compute_graph_accuracy_reward(shd=15, n_edges_true=5)
        assert reward == 0.0

    def test_efficiency_reward(self):
        assert self.calc.compute_efficiency_reward(0) == 50.0
        assert self.calc.compute_efficiency_reward(25) == 0.0
        assert self.calc.compute_efficiency_reward(10) == 30.0

    def test_confounder_correct_detection(self):
        bonus = self.calc.compute_confounder_bonus([{"nodes": ["X0"]}], True)
        assert bonus == 20.0

    def test_confounder_false_positive(self):
        penalty = self.calc.compute_confounder_bonus([{"nodes": ["X0"]}], False)
        assert penalty == -10.0

    def test_confounder_false_negative(self):
        penalty = self.calc.compute_confounder_bonus([], True)
        assert penalty == -5.0

    def test_step_costs(self):
        assert self.calc.compute_step_reward("observe") == -0.1
        assert self.calc.compute_step_reward("intervene") == -1.0
        assert self.calc.compute_step_reward("add_edge") == -0.05
        assert self.calc.compute_step_reward("add_edge", True) == 0.5
        assert self.calc.compute_step_reward("add_edge", False) == -1.0
        assert self.calc.compute_step_reward("remove_edge") == 0.0
        assert self.calc.compute_step_reward("hypothesize_confounder") == -0.5

    def test_cycle_penalty(self):
        G = nx.DiGraph([("A", "B"), ("B", "A")])
        assert self.calc.compute_cycle_penalty(G) == -5.0

    def test_no_cycle_no_penalty(self):
        G = nx.DiGraph([("A", "B"), ("B", "C")])
        assert self.calc.compute_cycle_penalty(G) == 0.0


class TestGraphMetrics:
    def test_shd_identical_graphs(self):
        G = nx.DiGraph([("A", "B"), ("B", "C")])
        assert structural_hamming_distance(G, G) == 0

    def test_shd_missing_edge(self):
        pred = nx.DiGraph([("A", "B")])
        truth = nx.DiGraph([("A", "B"), ("B", "C")])
        assert structural_hamming_distance(pred, truth) == 1

    def test_shd_extra_edge(self):
        pred = nx.DiGraph([("A", "B"), ("B", "C"), ("A", "C")])
        truth = nx.DiGraph([("A", "B"), ("B", "C")])
        assert structural_hamming_distance(pred, truth) == 1

    def test_shd_reversed_edge(self):
        pred = nx.DiGraph([("B", "A")])
        truth = nx.DiGraph([("A", "B")])
        assert structural_hamming_distance(pred, truth) == 1

    def test_precision_recall_perfect(self):
        G = nx.DiGraph([("A", "B"), ("B", "C")])
        p, r, f1 = edge_precision_recall_f1(G, G)
        assert p == 1.0 and r == 1.0 and f1 == 1.0

    def test_precision_recall_empty(self):
        pred = nx.DiGraph()
        truth = nx.DiGraph([("A", "B")])
        p, r, f1 = edge_precision_recall_f1(pred, truth)
        assert p == 0.0 and r == 0.0 and f1 == 0.0


class TestEnvironment:
    def setup_method(self):
        config = EnvironmentConfig(max_episode_steps=20, intervention_budget=5)
        self.env = CausalDiscoveryEnvironment(config=config)

    def test_reset_returns_observation(self):
        obs = self.env.reset(seed=42)
        assert obs.done is False
        assert obs.reward == 0.0
        assert "variables" in obs.metadata
        assert len(obs.metadata["variables"]) >= 3

    def test_reset_seed_zero_is_deterministic(self):
        obs1 = self.env.reset(seed=0)
        meta1 = obs1.metadata
        obs2 = self.env.reset(seed=0)
        meta2 = obs2.metadata
        assert meta1["variables"] == meta2["variables"]
        assert meta1["difficulty"] == meta2["difficulty"]
        assert meta1["motif_type"] == meta2["motif_type"]
        assert meta1["correlations"] == meta2["correlations"]

    def test_observe_action(self):
        self.env.reset(seed=42)
        vars = self.env._sem.get_observed_variables()
        result = self.env._handle_observe(vars[0])
        assert "correlations" in result
        assert "mean" in result

    def test_intervene_action(self):
        self.env.reset(seed=42)
        vars = self.env._sem.get_observed_variables()
        result = self.env._handle_intervene(vars[0], 5.0)
        assert "effects_on_other_variables" in result
        assert result["budget_remaining"] == 4

    def test_add_edge_action(self):
        self.env.reset(seed=42)
        vars = self.env._sem.get_observed_variables()
        result = self.env._handle_add_edge(vars[0], vars[1])
        assert "edge_added" in result

    def test_submit_graph(self):
        self.env.reset(seed=42)
        result = self.env._handle_submit_graph()
        assert "final_reward" in result
        assert "metrics" in result
        assert self.env._done is True

    def test_budget_exhaustion(self):
        config = EnvironmentConfig(intervention_budget=2)
        env = CausalDiscoveryEnvironment(config=config)
        env.reset(seed=42)
        vars = env._sem.get_observed_variables()
        env._handle_intervene(vars[0], 1.0)
        env._handle_intervene(vars[0], 2.0)
        result = env._handle_intervene(vars[0], 3.0)
        assert "error" in result

    def test_invalid_variable(self):
        self.env.reset(seed=42)
        result = self.env._handle_observe("NONEXISTENT")
        assert "error" in result

    def test_episode_status(self):
        self.env.reset(seed=42)
        status = self.env._get_episode_status()
        assert "variables" in status
        assert "budget_remaining" in status
        assert status["done"] is False
