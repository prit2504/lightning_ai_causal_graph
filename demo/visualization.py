"""
Graph visualization helpers for demo and evaluation.
"""
import os
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


def plot_dag(
    G: nx.DiGraph,
    title: str = "Causal Graph",
    highlight_edges: Optional[List[Tuple]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6),
):
    """Render a DAG using networkx + matplotlib.

    Args:
        G: The directed graph to visualize.
        title: Plot title.
        highlight_edges: Edges to highlight in red (e.g., incorrect edges).
        save_path: Path to save the figure. If None, displays interactively.
        figsize: Figure size.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required for visualization. Install with: pip install matplotlib")
        return

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    pos = nx.spring_layout(G, seed=42, k=2)

    # Color nodes
    colors = []
    for n in G.nodes():
        if G.nodes[n].get("observed", True):
            colors.append("#4ECDC4")  # Teal for observed
        else:
            colors.append("#FF6B6B")  # Red for hidden

    # Draw base edges
    edge_colors = []
    for e in G.edges():
        if highlight_edges and e in highlight_edges:
            edge_colors.append("#FF6B6B")
        else:
            edge_colors.append("#2C3E50")

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=800, edgecolors="#2C3E50")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=12, font_weight="bold")
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, arrows=True,
                           arrowsize=20, width=2, connectionstyle="arc3,rad=0.1")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_reward_curve(
    rewards: List[float],
    title: str = "Training Reward Curve",
    save_path: Optional[str] = None,
):
    """Plot reward over training steps."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rewards, color="#4ECDC4", linewidth=1.5, alpha=0.5, label="Raw")

    # Smoothed
    if len(rewards) > 20:
        window = min(50, len(rewards) // 5)
        smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
        ax.plot(range(window-1, len(rewards)), smoothed, color="#2C3E50",
                linewidth=2.5, label=f"Smoothed (w={window})")

    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Reward", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def plot_comparison_bars(
    baseline_metrics: Dict,
    trained_metrics: Dict,
    save_path: Optional[str] = None,
):
    """Side-by-side bar chart comparing baseline vs trained metrics."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required.")
        return

    keys = ["f1", "precision", "recall", "success", "confounder_accuracy"]
    labels = ["F1 Score", "Precision", "Recall", "Success Rate", "Confounder\nDetection"]

    baseline_vals = [baseline_metrics.get(f"{k}_mean", 0) for k in keys]
    trained_vals = [trained_metrics.get(f"{k}_mean", 0) for k in keys]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, baseline_vals, width, label="Baseline",
                   color="#FF6B6B", alpha=0.8)
    bars2 = ax.bar(x + width/2, trained_vals, width, label="Trained",
                   color="#4ECDC4", alpha=0.8)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Baseline vs Trained Agent Performance", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}", ha="center", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()
