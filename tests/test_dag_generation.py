"""Unit tests for DAG generation and SEM simulation."""
import pytest
import networkx as nx
import numpy as np

from causal_graph_sandbox.graph_generator.dag_generator import CausalGraphGenerator
from causal_graph_sandbox.graph_generator.motifs import (
    create_chain, create_fork, create_collider, create_diamond,
    create_m_structure, get_motif, MOTIF_REGISTRY,
)
from causal_graph_sandbox.graph_generator.structural_equations import StructuralEquationModel


class TestMotifs:
    def test_chain_is_dag(self):
        G = create_chain(5)
        assert nx.is_directed_acyclic_graph(G)
        assert len(G.nodes()) == 5
        assert len(G.edges()) == 4

    def test_fork_structure(self):
        G = create_fork()
        assert nx.is_directed_acyclic_graph(G)
        assert len(G.nodes()) == 3

    def test_collider_structure(self):
        G = create_collider()
        assert nx.is_directed_acyclic_graph(G)
        assert G.in_degree("X2") == 2

    def test_diamond_structure(self):
        G = create_diamond()
        assert nx.is_directed_acyclic_graph(G)
        assert len(G.edges()) == 4

    def test_m_structure(self):
        G = create_m_structure()
        assert nx.is_directed_acyclic_graph(G)
        assert len(G.edges()) == 3

    def test_all_motifs_are_dags(self):
        for name in MOTIF_REGISTRY:
            G = get_motif(name)
            assert nx.is_directed_acyclic_graph(G), f"{name} is not a DAG"

    def test_unknown_motif_raises(self):
        with pytest.raises(ValueError):
            get_motif("nonexistent_motif")


class TestDAGGenerator:
    def setup_method(self):
        self.gen = CausalGraphGenerator(seed=42)

    def test_random_dag_is_acyclic(self):
        for n in range(3, 9):
            G = self.gen.generate_random_dag(n)
            assert nx.is_directed_acyclic_graph(G)
            assert len(G.nodes()) == n

    def test_random_dag_deterministic(self):
        gen1 = CausalGraphGenerator(seed=42)
        gen2 = CausalGraphGenerator(seed=42)
        G1 = gen1.generate_random_dag(6)
        G2 = gen2.generate_random_dag(6)
        assert set(G1.edges()) == set(G2.edges())

    def test_confounder_addition(self):
        G = self.gen.generate_random_dag(5)
        G = self.gen.add_hidden_confounder(G)
        hidden = [n for n in G.nodes() if not G.nodes[n].get("observed", True)]
        assert len(hidden) >= 1
        assert nx.is_directed_acyclic_graph(G)

    def test_curriculum_distribution(self):
        dags = self.gen.generate_curriculum_dags(100)
        assert len(dags) == 100
        difficulties = [d["difficulty"] for d in dags]
        assert "simple" in difficulties
        assert "medium" in difficulties
        assert "complex" in difficulties

    def test_graph_serialization_roundtrip(self):
        G = self.gen.generate_random_dag(5)
        adj = self.gen.graph_to_adjacency(G)
        G2 = self.gen.adjacency_to_graph(adj)
        assert set(G.edges()) == set(G2.edges())
        assert set(G.nodes()) == set(G2.nodes())

    def test_motif_generation(self):
        for motif in MOTIF_REGISTRY:
            G = self.gen.generate_with_motif(motif, n_extra_nodes=2)
            assert nx.is_directed_acyclic_graph(G)


class TestSEM:
    def setup_method(self):
        gen = CausalGraphGenerator(seed=42)
        self.G = gen.generate_random_dag(5, edge_prob=0.4)
        self.sem = StructuralEquationModel(self.G, noise_std=0.1, seed=42)

    def test_observational_data_shape(self):
        data = self.sem.generate_observational_data(100)
        obs_vars = self.sem.get_observed_variables()
        assert data.shape[0] == 100
        assert set(data.columns) == set(obs_vars)

    def test_interventional_data(self):
        obs_vars = self.sem.get_observed_variables()
        var = obs_vars[0]
        int_data = self.sem.intervene(var, 5.0, 50)
        assert int_data.shape[0] == 50
        # Intervened variable should be constant
        assert np.allclose(int_data[var].values, 5.0)

    def test_correlation_matrix(self):
        data = self.sem.generate_observational_data(200)
        corr = self.sem.get_correlation_matrix(data)
        assert corr.shape[0] == corr.shape[1]
        # Diagonal should be 1.0
        np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)

    def test_hidden_variables_excluded(self):
        gen = CausalGraphGenerator(seed=42)
        G = gen.generate_random_dag(5)
        G = gen.add_hidden_confounder(G)
        sem = StructuralEquationModel(G, seed=42)
        data = sem.generate_observational_data(50)
        hidden = sem.get_hidden_variables()
        for h in hidden:
            assert h not in data.columns

    def test_sem_equation_types(self):
        for eq_type in ["linear", "nonlinear", "mixed"]:
            sem = StructuralEquationModel(self.G, equation_type=eq_type, seed=42)
            data = sem.generate_observational_data(50)
            assert data.shape[0] == 50
