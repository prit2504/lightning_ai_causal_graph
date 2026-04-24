"""
Configuration parameters for the Causal Graph Sandbox environment.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class EnvironmentConfig:
    """Master configuration for the causal discovery environment."""

    # Graph generation
    min_nodes: int = 4
    max_nodes: int = 8
    confounder_probability: float = 0.3
    edge_density_range: tuple = (0.2, 0.5)

    # Episode limits
    max_episode_steps: int = 50
    intervention_budget: int = 20

    # SEM parameters
    noise_std: float = 0.1
    equation_type: str = "mixed"  # "linear", "nonlinear", "mixed"
    n_observational_samples: int = 100
    n_interventional_samples: int = 50

    # Reward weights
    reward_weights: Dict[str, float] = field(default_factory=lambda: {
        "accuracy": 1.0,
        "efficiency": 0.5,
        "confounder": 0.3,
        "step": 0.1,
    })

    # Reward parameters
    max_accuracy_reward: float = 100.0
    shd_penalty_per_unit: float = 10.0
    max_efficiency_reward: float = 50.0
    confounder_correct_bonus: float = 20.0
    confounder_false_positive_penalty: float = -10.0
    confounder_false_negative_penalty: float = -5.0
    cycle_penalty: float = -0.5   # v3: was -5.0 — still punish but don't destroy reward

    # Step costs (v3: reduced so shaping rewards aren't overwhelmed)
    observe_cost: float = -0.01       # v3: was -0.1 — observe is near-free
    intervene_cost: float = -0.05     # v3: was -1.0 — CRITICAL FIX, interventions are valuable
    add_edge_cost: float = 0.0        # v3: was -0.05 — edge-building is the goal
    remove_edge_cost: float = 0.0
    hypothesize_confounder_cost: float = -0.02  # v3: was -0.5 — hypothesizing is good
    correct_edge_reward: float = 0.5
    wrong_edge_penalty: float = -0.5  # v3: was -1.0 — softer penalty

    # Dataset generation
    n_training_graphs: int = 1000
    curriculum_distribution: Dict[str, float] = field(default_factory=lambda: {
        "simple": 0.30,   # 3-4 nodes, chain/fork
        "medium": 0.40,   # 5-6 nodes, with confounder
        "complex": 0.30,  # 7-8 nodes, mixed motifs
    })


# Default config instance
DEFAULT_CONFIG = EnvironmentConfig()
