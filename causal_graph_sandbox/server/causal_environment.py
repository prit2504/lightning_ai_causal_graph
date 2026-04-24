"""
Causal discovery environment exposed through MCP tools.
"""

from typing import List, Optional
from uuid import uuid4

import networkx as nx
import numpy as np
from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.types import Action, Observation, State

from ..config import DEFAULT_CONFIG, EnvironmentConfig
from ..graph_generator.dag_generator import CausalGraphGenerator
from ..graph_generator.structural_equations import StructuralEquationModel
from ..reward.reward_calculator import RewardCalculator
from ..utils.graph_metrics import edge_precision_recall_f1, structural_hamming_distance


class CausalDiscoveryEnvironment(MCPEnvironment):
    """OpenEnv environment for causal graph discovery via interventions."""

    SUPPORTS_CONCURRENT_SESSIONS = False

    def __init__(self, config: Optional[EnvironmentConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.graph_gen = CausalGraphGenerator(
            min_nodes=self.config.min_nodes,
            max_nodes=self.config.max_nodes,
            confounder_probability=self.config.confounder_probability,
            edge_density_range=self.config.edge_density_range,
        )
        self.reward_calc = RewardCalculator(self.config)

        self._ground_truth_dag = None
        self._sem = None
        self._proposed_graph = nx.DiGraph()
        self._confounder_hypotheses = []
        self._action_history = []
        self._interventions_used = 0
        self._obs_data = None
        self._episode_reward = 0.0
        self._done = False

        mcp = FastMCP("causal_graph_sandbox")
        self._register_tools(mcp)
        super().__init__(mcp)

        self._state = State(episode_id=str(uuid4()), step_count=0)

    def _register_tools(self, mcp: FastMCP):
        env = self

        @mcp.tool
        def observe(variable: str) -> dict:
            return env._handle_observe(variable)

        @mcp.tool
        def intervene(variable: str, value: float) -> dict:
            return env._handle_intervene(variable, value)

        @mcp.tool
        def add_edge(source: str, target: str) -> dict:
            return env._handle_add_edge(source, target)

        @mcp.tool
        def remove_edge(source: str, target: str) -> dict:
            return env._handle_remove_edge(source, target)

        @mcp.tool
        def hypothesize_confounder(affected_nodes: str) -> dict:
            nodes = [n.strip() for n in affected_nodes.split(",")]
            return env._handle_hypothesize_confounder(nodes)

        @mcp.tool
        def submit_graph() -> dict:
            return env._handle_submit_graph()

        @mcp.tool
        def get_status() -> dict:
            return env._get_episode_status()

    def _begin_tool_step(self) -> Optional[dict]:
        if self._done:
            return {"error": "Episode is done. Call reset to start a new episode."}
        self._state.step_count += 1
        return None

    def _handle_observe(self, variable: str) -> dict:
        step_error = self._begin_tool_step()
        if step_error:
            return step_error

        obs_vars = self._sem.get_observed_variables()
        if variable not in obs_vars:
            return {"error": f"Unknown variable '{variable}'. Available: {obs_vars}"}

        data = self._obs_data
        if data is None:
            data = self._sem.generate_observational_data(self.config.n_observational_samples)
            self._obs_data = data
        corr = self._sem.get_correlation_matrix(data)

        step_reward = self.reward_calc.compute_step_reward("observe")
        self._episode_reward += step_reward
        self._action_history.append(
            {
                "step": self._state.step_count,
                "action": "observe",
                "variable": variable,
                "reward": step_reward,
            }
        )

        result = {
            "variable": variable,
            "values_sample": data[variable].head(10).tolist(),
            "mean": float(data[variable].mean()),
            "std": float(data[variable].std()),
            "correlations": {
                col: round(float(corr.loc[variable, col]), 3) for col in corr.columns
            },
            "message": f"Observed {variable}. Remember: correlation != causation!",
            "step_reward": step_reward,
        }
        self._check_episode_limit()
        return result

    def _handle_intervene(self, variable: str, value: float) -> dict:
        step_error = self._begin_tool_step()
        if step_error:
            return {"error": "Episode is done."}

        obs_vars = self._sem.get_observed_variables()
        if variable not in obs_vars:
            return {"error": f"Unknown variable '{variable}'. Available: {obs_vars}"}

        if self._interventions_used >= self.config.intervention_budget:
            return {
                "error": (
                    f"Intervention budget exhausted ({self.config.intervention_budget})."
                )
            }

        int_data = self._sem.intervene(variable, value, self.config.n_interventional_samples)
        obs_data = self._obs_data
        if obs_data is None or len(obs_data) < self.config.n_interventional_samples:
            obs_data = self._sem.generate_observational_data(
                self.config.n_interventional_samples
            )

        self._interventions_used += 1
        step_reward = self.reward_calc.compute_step_reward("intervene")
        self._episode_reward += step_reward
        self._action_history.append(
            {
                "step": self._state.step_count,
                "action": "intervene",
                "variable": variable,
                "value": value,
                "reward": step_reward,
            }
        )

        comparison = {}
        threshold = 3 * self.config.noise_std
        for col in int_data.columns:
            if col == variable:
                continue
            obs_mean = float(obs_data[col].mean())
            int_mean = float(int_data[col].mean())
            diff = int_mean - obs_mean
            comparison[col] = {
                "observational_mean": round(obs_mean, 3),
                "interventional_mean": round(int_mean, 3),
                "difference": round(diff, 3),
                "likely_causal": abs(diff) > threshold,
            }

        result = {
            "intervention": f"do({variable} = {value})",
            "effects_on_other_variables": comparison,
            "budget_remaining": self.config.intervention_budget - self._interventions_used,
            "message": (
                f"Intervened on {variable}={value}. Variables with large differences "
                f"are likely caused by {variable}."
            ),
            "step_reward": step_reward,
        }
        self._check_episode_limit()
        return result

    def _handle_add_edge(self, source: str, target: str) -> dict:
        step_error = self._begin_tool_step()
        if step_error:
            return {"error": "Episode is done."}

        obs_vars = self._sem.get_observed_variables()
        if source not in obs_vars or target not in obs_vars:
            return {"error": f"Invalid nodes. Available: {obs_vars}"}
        if source == target:
            return {"error": "Cannot add self-loop."}

        test_graph = self._proposed_graph.copy()
        test_graph.add_nodes_from(obs_vars)
        test_graph.add_edge(source, target)

        if not nx.is_directed_acyclic_graph(test_graph):
            step_reward = self.reward_calc.compute_cycle_penalty(test_graph)
            self._episode_reward += step_reward
            self._action_history.append(
                {
                    "step": self._state.step_count,
                    "action": "add_edge",
                    "source": source,
                    "target": target,
                    "reward": step_reward,
                    "rejected": True,
                }
            )
            self._check_episode_limit()
            return {
                "error": f"Adding {source} -> {target} would create a cycle. Rejected.",
                "current_edges": list(self._proposed_graph.edges()),
                "step_reward": step_reward,
            }

        self._proposed_graph = test_graph
        step_reward = self.reward_calc.compute_step_reward("add_edge")
        self._episode_reward += step_reward
        self._action_history.append(
            {
                "step": self._state.step_count,
                "action": "add_edge",
                "source": source,
                "target": target,
                "reward": step_reward,
            }
        )

        result = {
            "edge_added": f"{source} -> {target}",
            "current_edges": list(self._proposed_graph.edges()),
            "is_dag": True,
            "message": f"Added edge {source} -> {target}.",
            "step_reward": step_reward,
        }
        self._check_episode_limit()
        return result

    def _handle_remove_edge(self, source: str, target: str) -> dict:
        step_error = self._begin_tool_step()
        if step_error:
            return {"error": "Episode is done."}

        if self._proposed_graph.has_edge(source, target):
            self._proposed_graph.remove_edge(source, target)
            msg = f"Removed edge {source} -> {target}."
        else:
            msg = f"Edge {source} -> {target} not found in belief graph."

        step_reward = self.reward_calc.compute_step_reward("remove_edge")
        self._episode_reward += step_reward
        self._action_history.append(
            {
                "step": self._state.step_count,
                "action": "remove_edge",
                "source": source,
                "target": target,
                "reward": step_reward,
            }
        )

        self._check_episode_limit()
        return {
            "current_edges": list(self._proposed_graph.edges()),
            "message": msg,
            "step_reward": step_reward,
        }

    def _handle_hypothesize_confounder(self, affected_nodes: List[str]) -> dict:
        step_error = self._begin_tool_step()
        if step_error:
            return {"error": "Episode is done."}

        obs_vars = self._sem.get_observed_variables()
        valid_nodes = [n for n in affected_nodes if n in obs_vars]
        if len(valid_nodes) < 2:
            return {
                "error": f"Need at least 2 valid observed nodes. Got: {affected_nodes}"
            }

        hypothesis = {"affected_nodes": valid_nodes}
        self._confounder_hypotheses.append(hypothesis)

        step_reward = self.reward_calc.compute_step_reward("hypothesize_confounder")
        self._episode_reward += step_reward
        self._action_history.append(
            {
                "step": self._state.step_count,
                "action": "hypothesize_confounder",
                "affected_nodes": valid_nodes,
                "reward": step_reward,
            }
        )

        self._check_episode_limit()
        return {
            "confounder_hypothesis": hypothesis,
            "total_hypotheses": len(self._confounder_hypotheses),
            "message": f"Recorded hypothesis: hidden confounder affecting {valid_nodes}.",
            "step_reward": step_reward,
        }

    def _handle_submit_graph(self) -> dict:
        step_error = self._begin_tool_step()
        if step_error:
            return {"error": "Episode is done."}

        step_cost_total = self._episode_reward
        self._done = True
        gt_obs = self._get_observed_ground_truth()
        has_confounder = len(self._sem.get_hidden_variables()) > 0

        self._proposed_graph.add_nodes_from(self._sem.get_observed_variables())

        final_reward = self.reward_calc.compute_total_reward(
            proposed_graph=self._proposed_graph,
            ground_truth=self._ground_truth_dag,
            n_interventions=self._interventions_used,
            confounder_hypotheses=self._confounder_hypotheses,
            true_has_confounder=has_confounder,
            accumulated_step_reward=self._episode_reward,
            is_final=True,
            action_type="submit_graph",
        )
        self._episode_reward = final_reward

        shd = structural_hamming_distance(self._proposed_graph, gt_obs)
        precision, recall, f1 = edge_precision_recall_f1(self._proposed_graph, gt_obs)

        return {
            "final_reward": round(final_reward, 4),
            "step_cost_total": round(step_cost_total, 4),
            "metrics": {
                "structural_hamming_distance": shd,
                "edge_precision": round(precision, 3),
                "edge_recall": round(recall, 3),
                "edge_f1": round(f1, 3),
                "interventions_used": self._interventions_used,
                "confounder_detected": len(self._confounder_hypotheses) > 0,
                "true_has_confounder": has_confounder,
            },
            "your_graph": list(self._proposed_graph.edges()),
            "true_graph": list(gt_obs.edges()),
            "message": (
                f"Episode complete! SHD={shd}, F1={f1:.3f}, Reward={final_reward:.4f}"
            ),
        }

    def _get_observed_ground_truth(self) -> nx.DiGraph:
        obs_nodes = [
            n
            for n in self._ground_truth_dag.nodes()
            if self._ground_truth_dag.nodes[n].get("observed", True)
        ]
        return self._ground_truth_dag.subgraph(obs_nodes).copy()

    def _get_episode_status(self) -> dict:
        obs_vars = self._sem.get_observed_variables() if self._sem else []
        return {
            "variables": obs_vars,
            "belief_graph_edges": list(self._proposed_graph.edges()),
            "interventions_used": self._interventions_used,
            "budget_remaining": self.config.intervention_budget - self._interventions_used,
            "steps_taken": self._state.step_count,
            "max_steps": self.config.max_episode_steps,
            "confounder_hypotheses": self._confounder_hypotheses,
            "action_history": self._action_history[-10:],
            "episode_reward": round(self._episode_reward, 3),
            "done": self._done,
            "initial_sample_data": getattr(self, "_initial_sample_data", {}),
        }

    def _check_episode_limit(self):
        if self._state.step_count >= self.config.max_episode_steps and not self._done:
            self._done = True

    def reset(self, seed=None, episode_id=None, **kwargs) -> Observation:
        rng_seed = seed if seed is not None else np.random.randint(0, 100000)
        self.graph_gen.rng = np.random.RandomState(rng_seed)

        dag_info = self.graph_gen.generate_curriculum_dags(n_graphs=1)[0]
        self._ground_truth_dag = dag_info["graph"]

        self._sem = StructuralEquationModel(
            self._ground_truth_dag,
            noise_std=self.config.noise_std,
            equation_type=self.config.equation_type,
            seed=rng_seed,
        )

        self._proposed_graph = nx.DiGraph()
        self._confounder_hypotheses = []
        self._action_history = []
        self._interventions_used = 0
        self._obs_data = None
        self._episode_reward = 0.0
        self._done = False

        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)

        obs_data = self._sem.generate_observational_data(self.config.n_observational_samples)
        self._obs_data = obs_data
        corr = self._sem.get_correlation_matrix(obs_data)
        obs_vars = self._sem.get_observed_variables()
        self._initial_sample_data = {col: obs_data[col].head(5).tolist() for col in obs_vars}

        initial_info = {
            "status": "ready",
            "variables": obs_vars,
            "n_variables": len(obs_vars),
            "difficulty": dag_info["difficulty"],
            "motif_type": dag_info["motif_type"],
            "sample_data": {col: obs_data[col].head(5).tolist() for col in obs_vars},
            "correlations": {
                col: {c2: round(float(corr.loc[col, c2]), 3) for c2 in corr.columns}
                for col in corr.index
            },
            "intervention_budget": self.config.intervention_budget,
            "max_steps": self.config.max_episode_steps,
            "instructions": (
                "Discover the causal graph. Use observe() for correlations, "
                "intervene() for causal tests. Add edges with add_edge(). "
                "Submit with submit_graph(). Correlation != causation!"
            ),
        }

        return Observation(done=False, reward=0.0, metadata=initial_info)

    def _step_impl(self, action: Action, timeout_s=None, **kwargs) -> Observation:
        return Observation(
            done=self._done,
            reward=self._episode_reward,
            metadata={"error": "Use MCP tools (observe, intervene, add_edge, etc.)"},
        )

    def step(self, action: Action, timeout_s=None, **kwargs) -> Observation:
        result = super().step(action, timeout_s=timeout_s, **kwargs)
        if self._done:
            result.done = True
            result.reward = self._episode_reward
        return result

    async def step_async(self, action: Action, timeout_s=None, **kwargs) -> Observation:
        result = await super().step_async(action, timeout_s=timeout_s, **kwargs)
        if self._done:
            result.done = True
            result.reward = self._episode_reward
        return result

    @property
    def state(self) -> State:
        return self._state
