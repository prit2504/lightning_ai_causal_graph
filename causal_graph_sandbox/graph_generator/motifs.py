"""
Causal motif templates for generating structured DAGs.

Provides factory functions for common causal structures:
- Chain (mediation): A → B → C
- Fork (common cause): A ← B → C
- Collider (selection bias): A → C ← B
- Diamond (multiple paths): A → B → D, A → C → D
- M-structure: A → C ← B with A → B
"""

import networkx as nx
from typing import List, Optional


def create_chain(n_nodes: int = 3, prefix: str = "X") -> nx.DiGraph:
    """Create a chain/mediation motif: X0 → X1 → X2 → ... → Xn.

    Args:
        n_nodes: Number of nodes in the chain (minimum 2).
        prefix: Variable name prefix.

    Returns:
        A directed acyclic graph representing a chain.
    """
    G = nx.DiGraph()
    nodes = [f"{prefix}{i}" for i in range(n_nodes)]
    G.add_nodes_from(nodes, observed=True)
    for i in range(len(nodes) - 1):
        G.add_edge(nodes[i], nodes[i + 1])
    return G


def create_fork(prefix: str = "X") -> nx.DiGraph:
    """Create a fork/common cause motif: X0 ← X1 → X2.

    The common cause X1 generates spurious correlation between X0 and X2.

    Args:
        prefix: Variable name prefix.

    Returns:
        A directed acyclic graph representing a fork.
    """
    G = nx.DiGraph()
    nodes = [f"{prefix}0", f"{prefix}1", f"{prefix}2"]
    G.add_nodes_from(nodes, observed=True)
    G.add_edge(nodes[1], nodes[0])  # X1 → X0
    G.add_edge(nodes[1], nodes[2])  # X1 → X2
    return G


def create_collider(prefix: str = "X") -> nx.DiGraph:
    """Create a collider/selection bias motif: X0 → X2 ← X1.

    X0 and X1 are marginally independent but become dependent
    when conditioning on X2.

    Args:
        prefix: Variable name prefix.

    Returns:
        A directed acyclic graph representing a collider.
    """
    G = nx.DiGraph()
    nodes = [f"{prefix}0", f"{prefix}1", f"{prefix}2"]
    G.add_nodes_from(nodes, observed=True)
    G.add_edge(nodes[0], nodes[2])  # X0 → X2
    G.add_edge(nodes[1], nodes[2])  # X1 → X2
    return G


def create_diamond(prefix: str = "X") -> nx.DiGraph:
    """Create a diamond motif: X0 → X1 → X3, X0 → X2 → X3.

    Multiple causal paths from X0 to X3.

    Args:
        prefix: Variable name prefix.

    Returns:
        A directed acyclic graph representing a diamond.
    """
    G = nx.DiGraph()
    nodes = [f"{prefix}0", f"{prefix}1", f"{prefix}2", f"{prefix}3"]
    G.add_nodes_from(nodes, observed=True)
    G.add_edge(nodes[0], nodes[1])  # X0 → X1
    G.add_edge(nodes[0], nodes[2])  # X0 → X2
    G.add_edge(nodes[1], nodes[3])  # X1 → X3
    G.add_edge(nodes[2], nodes[3])  # X2 → X3
    return G


def create_m_structure(prefix: str = "X") -> nx.DiGraph:
    """Create an M-structure: X0 → X2 ← X1 with X0 → X1.

    Complex causal flow combining collider with direct edge.

    Args:
        prefix: Variable name prefix.

    Returns:
        A directed acyclic graph representing an M-structure.
    """
    G = nx.DiGraph()
    nodes = [f"{prefix}0", f"{prefix}1", f"{prefix}2"]
    G.add_nodes_from(nodes, observed=True)
    G.add_edge(nodes[0], nodes[2])  # X0 → X2
    G.add_edge(nodes[1], nodes[2])  # X1 → X2
    G.add_edge(nodes[0], nodes[1])  # X0 → X1
    return G


def create_instrument(prefix: str = "X") -> nx.DiGraph:
    """Create an instrument motif: Z → X → Y (Z is instrument for X→Y).

    Z affects Y only through X, useful for identifying causal effects.

    Args:
        prefix: Variable name prefix.

    Returns:
        A directed acyclic graph representing an instrumental variable structure.
    """
    G = nx.DiGraph()
    nodes = [f"{prefix}0", f"{prefix}1", f"{prefix}2"]
    G.add_nodes_from(nodes, observed=True)
    G.add_edge(nodes[0], nodes[1])  # Z → X
    G.add_edge(nodes[1], nodes[2])  # X → Y
    return G


def create_mediator_with_direct(prefix: str = "X") -> nx.DiGraph:
    """Create a partial mediation motif: X0 → X1 → X2 and X0 → X2.

    X1 mediates part of the effect of X0 on X2.

    Args:
        prefix: Variable name prefix.

    Returns:
        A directed acyclic graph with partial mediation.
    """
    G = nx.DiGraph()
    nodes = [f"{prefix}0", f"{prefix}1", f"{prefix}2"]
    G.add_nodes_from(nodes, observed=True)
    G.add_edge(nodes[0], nodes[1])  # X0 → X1
    G.add_edge(nodes[1], nodes[2])  # X1 → X2
    G.add_edge(nodes[0], nodes[2])  # X0 → X2 (direct)
    return G


MOTIF_REGISTRY = {
    "chain": create_chain,
    "fork": create_fork,
    "collider": create_collider,
    "diamond": create_diamond,
    "m_structure": create_m_structure,
    "instrument": create_instrument,
    "mediator": create_mediator_with_direct,
}


def get_motif(motif_type: str, **kwargs) -> nx.DiGraph:
    """Get a motif graph by type name.

    Args:
        motif_type: One of the registered motif names.
        **kwargs: Additional keyword arguments passed to the motif factory.

    Returns:
        A directed acyclic graph of the specified motif type.

    Raises:
        ValueError: If motif_type is not recognized.
    """
    if motif_type not in MOTIF_REGISTRY:
        raise ValueError(
            f"Unknown motif type: {motif_type}. "
            f"Available: {list(MOTIF_REGISTRY.keys())}"
        )
    return MOTIF_REGISTRY[motif_type](**kwargs)
