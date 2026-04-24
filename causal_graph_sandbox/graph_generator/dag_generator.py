"""
Random DAG generation with causal motifs and confounders.

Generates diverse causal graphs for training episodes with controllable
complexity, motif composition, and hidden confounder injection.
"""

import random
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from .motifs import MOTIF_REGISTRY, get_motif


class CausalGraphGenerator:
    """Generates random causal DAGs with structural motifs and confounders."""

    def __init__(
        self,
        min_nodes: int = 4,
        max_nodes: int = 8,
        confounder_probability: float = 0.3,
        edge_density_range: Tuple[float, float] = (0.2, 0.5),
        seed: Optional[int] = None,
    ):
        self.min_nodes = min_nodes
        self.max_nodes = max_nodes
        self.confounder_probability = confounder_probability
        self.edge_density_range = edge_density_range
        self.rng = np.random.RandomState(seed)

    def generate_random_dag(
        self,
        n_nodes: int,
        edge_prob: Optional[float] = None,
    ) -> nx.DiGraph:
        """Create a random DAG using Erdős–Rényi with topological ordering.

        Ensures acyclic property by only allowing edges from lower to higher
        indices in a fixed ordering.

        Args:
            n_nodes: Number of nodes.
            edge_prob: Probability of each possible edge. If None, sampled
                from edge_density_range.

        Returns:
            A random directed acyclic graph.
        """
        if edge_prob is None:
            edge_prob = self.rng.uniform(*self.edge_density_range)

        G = nx.DiGraph()
        nodes = [f"X{i}" for i in range(n_nodes)]
        G.add_nodes_from(nodes, observed=True)

        # Only add edges from lower index to higher index → guaranteed acyclic
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if self.rng.random() < edge_prob:
                    G.add_edge(nodes[i], nodes[j])

        # Ensure the graph is connected (at least a spanning tree)
        if not nx.is_weakly_connected(G) and n_nodes > 1:
            components = list(nx.weakly_connected_components(G))
            for k in range(1, len(components)):
                # Connect each component to the previous one
                src_node = self.rng.choice(sorted(components[k - 1]))
                tgt_node = self.rng.choice(sorted(components[k]))
                # Maintain topological order
                src_idx = int(src_node[1:])
                tgt_idx = int(tgt_node[1:])
                if src_idx < tgt_idx:
                    G.add_edge(src_node, tgt_node)
                else:
                    G.add_edge(tgt_node, src_node)

        assert nx.is_directed_acyclic_graph(G), "Generated graph has cycles!"
        return G

    def generate_with_motif(
        self,
        motif_type: str,
        n_extra_nodes: int = 0,
    ) -> nx.DiGraph:
        """Generate a DAG built around a specific causal motif.

        Args:
            motif_type: One of "chain", "fork", "collider", "diamond",
                "m_structure", "instrument", "mediator", or "random".
            n_extra_nodes: Number of additional nodes to add beyond the motif.

        Returns:
            A directed acyclic graph containing the specified motif.
        """
        if motif_type == "random":
            motif_type = self.rng.choice(list(MOTIF_REGISTRY.keys()))

        G = get_motif(motif_type)

        # Add extra nodes connected to existing ones
        existing_nodes = sorted(G.nodes())
        for i in range(n_extra_nodes):
            new_node = f"X{len(existing_nodes) + i}"
            G.add_node(new_node, observed=True)

            # Connect to 1-2 existing nodes (maintaining DAG property)
            n_connections = min(self.rng.randint(1, 3), len(existing_nodes))
            targets = self.rng.choice(existing_nodes, size=n_connections, replace=False)

            for target in targets:
                # New node always gets higher index → add edge new→existing
                # or existing→new to maintain DAG
                if self.rng.random() < 0.5:
                    G.add_edge(new_node, target)
                else:
                    G.add_edge(target, new_node)

            existing_nodes.append(new_node)

        # Verify and fix acyclicity
        if not nx.is_directed_acyclic_graph(G):
            G = self._fix_cycles(G)

        return G

    def add_hidden_confounder(
        self,
        G: nx.DiGraph,
        n_affected: int = 2,
    ) -> nx.DiGraph:
        """Add an unobserved confounding variable to the graph.

        The confounder is marked with observed=False and affects 2+ observed nodes.
        The agent must infer its existence from data patterns.

        Args:
            G: The existing DAG.
            n_affected: Number of observed nodes affected by the confounder.

        Returns:
            The modified graph with a hidden confounder added.
        """
        observed_nodes = [n for n in G.nodes() if G.nodes[n].get("observed", True)]

        if len(observed_nodes) < n_affected:
            n_affected = len(observed_nodes)

        if n_affected < 2:
            return G  # Can't create meaningful confounder

        # Choose the confounder name
        existing_indices = []
        for n in G.nodes():
            if n.startswith("U"):
                try:
                    existing_indices.append(int(n[1:]))
                except ValueError:
                    pass
        confounder_idx = max(existing_indices, default=-1) + 1
        confounder_name = f"U{confounder_idx}"

        # Select affected nodes
        affected = self.rng.choice(observed_nodes, size=n_affected, replace=False)

        G.add_node(confounder_name, observed=False)
        for node in affected:
            G.add_edge(confounder_name, node)

        # Verify acyclicity (confounders are always source nodes, so safe)
        assert nx.is_directed_acyclic_graph(G), "Confounder introduced cycle!"
        return G

    def generate_curriculum_dags(
        self,
        n_graphs: int = 1000,
        distribution: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """Generate a diverse curriculum of DAGs for training.

        Args:
            n_graphs: Total number of graphs to generate.
            distribution: Dict mapping difficulty to proportion.
                Defaults to {"simple": 0.3, "medium": 0.4, "complex": 0.3}.

        Returns:
            List of dicts, each containing:
                - graph: nx.DiGraph
                - motif_type: str
                - difficulty: str
                - n_nodes: int
                - has_confounder: bool
                - observed_nodes: List[str]
                - hidden_nodes: List[str]
        """
        if distribution is None:
            distribution = {"simple": 0.30, "medium": 0.40, "complex": 0.30}

        dataset = []
        motif_types = list(MOTIF_REGISTRY.keys())

        for i in range(n_graphs):
            # Determine difficulty
            r = self.rng.random()
            if r < distribution.get("simple", 0.3):
                difficulty = "simple"
                n_nodes = self.rng.randint(3, 5)  # 3-4 nodes
                add_confounder = False
            elif r < distribution.get("simple", 0.3) + distribution.get("medium", 0.4):
                difficulty = "medium"
                n_nodes = self.rng.randint(5, 7)  # 5-6 nodes
                add_confounder = self.rng.random() < self.confounder_probability
            else:
                difficulty = "complex"
                n_nodes = self.rng.randint(7, 9)  # 7-8 nodes
                add_confounder = self.rng.random() < 0.6  # Higher confounder prob

            # Choose generation method
            if self.rng.random() < 0.5:
                # Motif-based
                motif = self.rng.choice(motif_types)
                motif_nodes = {"chain": 3, "fork": 3, "collider": 3,
                               "diamond": 4, "m_structure": 3,
                               "instrument": 3, "mediator": 3}
                extra = max(0, n_nodes - motif_nodes.get(motif, 3))
                G = self.generate_with_motif(motif, n_extra_nodes=extra)
            else:
                # Pure random
                motif = "random"
                G = self.generate_random_dag(n_nodes)

            # Add confounder if needed
            if add_confounder:
                G = self.add_hidden_confounder(G)

            observed_nodes = [n for n in G.nodes() if G.nodes[n].get("observed", True)]
            hidden_nodes = [n for n in G.nodes() if not G.nodes[n].get("observed", True)]

            dataset.append({
                "graph": G,
                "motif_type": motif,
                "difficulty": difficulty,
                "n_nodes": len(observed_nodes),
                "has_confounder": len(hidden_nodes) > 0,
                "observed_nodes": observed_nodes,
                "hidden_nodes": hidden_nodes,
            })

        return dataset

    def graph_to_adjacency(self, G: nx.DiGraph) -> Dict:
        """Convert a NetworkX DiGraph to a serializable adjacency dict.

        Args:
            G: The directed graph to convert.

        Returns:
            Dict with "nodes", "edges", and "node_attributes" keys.
        """
        return {
            "nodes": sorted(G.nodes()),
            "edges": list(G.edges()),
            "node_attributes": {
                n: dict(G.nodes[n]) for n in sorted(G.nodes())
            },
        }

    def adjacency_to_graph(self, adj: Dict) -> nx.DiGraph:
        """Convert an adjacency dict back to a NetworkX DiGraph.

        Args:
            adj: Dict with "nodes", "edges", and optionally "node_attributes".

        Returns:
            Reconstructed NetworkX DiGraph.
        """
        G = nx.DiGraph()
        G.add_nodes_from(adj["nodes"])
        G.add_edges_from(adj["edges"])
        for node, attrs in adj.get("node_attributes", {}).items():
            for k, v in attrs.items():
                G.nodes[node][k] = v
        return G

    def _fix_cycles(self, G: nx.DiGraph) -> nx.DiGraph:
        """Remove edges to break any cycles while preserving as many edges as possible."""
        while not nx.is_directed_acyclic_graph(G):
            try:
                cycle = nx.find_cycle(G)
                # Remove the last edge in the cycle
                G.remove_edge(*cycle[-1][:2])
            except nx.NetworkXNoCycle:
                break
        return G
