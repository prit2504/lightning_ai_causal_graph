"""
Structural Equation Model (SEM) simulator for causal data generation.
Supports linear, nonlinear, and mixed equations with do-calculus interventions.
"""
from typing import Dict, List, Optional
import networkx as nx
import numpy as np
import pandas as pd


class StructuralEquationModel:
    """Generates data from a causal DAG using structural equations."""

    def __init__(self, dag: nx.DiGraph, noise_std: float = 0.1,
                 equation_type: str = "mixed", seed: Optional[int] = None):
        assert nx.is_directed_acyclic_graph(dag), "Input must be a DAG"
        self.dag = dag
        self.noise_std = noise_std
        self.equation_type = equation_type
        self.rng = np.random.RandomState(seed)
        self.topo_order = list(nx.topological_sort(dag))
        self.equations = self._assign_equations()

    def _assign_equations(self) -> Dict:
        equations = {}
        nl_fns = ["sigmoid", "tanh", "square", "abs"]
        for node in self.topo_order:
            parents = list(self.dag.predecessors(node))
            if self.equation_type == "linear":
                eq_type = "linear"
            elif self.equation_type == "nonlinear":
                eq_type = "nonlinear"
            else:
                eq_type = "linear" if self.rng.random() < 0.7 else "nonlinear"
            weights = {}
            for p in parents:
                w = self.rng.uniform(-2.0, 2.0)
                if abs(w) < 0.3:
                    w = 0.5 * (1 if w >= 0 else -1)
                weights[p] = w
            eq = {"type": eq_type, "weights": weights,
                  "bias": self.rng.uniform(-1.0, 1.0), "parents": parents}
            if eq_type == "nonlinear":
                eq["nonlinear_fn"] = self.rng.choice(nl_fns)
            equations[node] = eq
        return equations

    def _compute_node(self, node: str, vals: Dict, n: int) -> np.ndarray:
        eq = self.equations[node]
        noise = self.rng.normal(0, self.noise_std, size=n)
        if not eq["parents"]:
            return eq["bias"] + self.rng.normal(0, 1.0, size=n) + noise
        s = np.full(n, eq["bias"])
        for p in eq["parents"]:
            if p in vals:
                s += eq["weights"][p] * vals[p]
        if eq["type"] == "nonlinear":
            fn = eq.get("nonlinear_fn", "sigmoid")
            if fn == "sigmoid":
                s = 1.0 / (1.0 + np.exp(-np.clip(s, -10, 10)))
            elif fn == "tanh":
                s = np.tanh(s)
            elif fn == "square":
                s = np.sign(s) * np.sqrt(np.abs(s))
            elif fn == "abs":
                s = np.abs(s)
        return s + noise

    def generate_observational_data(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate data from joint distribution WITHOUT interventions."""
        vals = {}
        for node in self.topo_order:
            vals[node] = self._compute_node(node, vals, n_samples)
        return pd.DataFrame({n: vals[n] for n in self.topo_order
                             if self.dag.nodes[n].get("observed", True)})

    def intervene(self, node: str, value: float, n_samples: int = 50) -> pd.DataFrame:
        """do(node=value): remove incoming edges, fix value, generate data."""
        vals = {}
        for cur in self.topo_order:
            if cur == node:
                vals[cur] = np.full(n_samples, value)
            else:
                vals[cur] = self._compute_node(cur, vals, n_samples)
        return pd.DataFrame({n: vals[n] for n in self.topo_order
                             if self.dag.nodes[n].get("observed", True)})

    def get_correlation_matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        return data.corr()

    def get_partial_correlation(self, data: pd.DataFrame) -> pd.DataFrame:
        cols = data.columns.tolist()
        n = len(cols)
        try:
            corr = data.corr().values + np.eye(n) * 1e-6
            prec = np.linalg.inv(corr)
            pc = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i == j:
                        pc[i][j] = 1.0
                    else:
                        pc[i][j] = -prec[i][j] / np.sqrt(prec[i][i] * prec[j][j])
            return pd.DataFrame(pc, index=cols, columns=cols)
        except np.linalg.LinAlgError:
            return data.corr()

    def get_observed_variables(self) -> List[str]:
        return [n for n in self.topo_order if self.dag.nodes[n].get("observed", True)]

    def get_hidden_variables(self) -> List[str]:
        return [n for n in self.topo_order if not self.dag.nodes[n].get("observed", True)]
