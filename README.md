# Causal Graph Sandbox

An OpenEnv environment for training and evaluating agents that must distinguish correlation from causation by running experiments (do-interventions) and submitting a directed acyclic graph (DAG).

This repo has two main entry points:
- An environment server (FastAPI/OpenEnv) exposing MCP-style tools like `observe`, `intervene`, `add_edge`, `submit_graph`.
- Training and inference utilities (GRPO notebook, Ollama inference loop).


## What The Agent Is Solving

Each episode contains a hidden ground-truth causal graph over variables like `X0..Xn` and sometimes hidden confounders `U0..Uk`.

The agent must:
1. Look at observational statistics (correlations).
2. Run interventions (do-calculus) to test causality.
3. Propose a belief graph edge-by-edge.
4. Submit a final DAG.

The environment evaluates the submitted graph against the (observed portion of) ground truth and returns metrics and a terminal reward.


## Step-by-Step Working (One Episode)

This section describes the actual runtime flow end-to-end, from server startup to terminal evaluation.

### 1. Start the environment server

You run the FastAPI/OpenEnv server created in `causal_graph_sandbox/server/app.py`:

```bash
uvicorn causal_graph_sandbox.server.app:app --host 0.0.0.0 --port 8000
```

### 2. Create a client and reset

The Python client `CausalGraphEnv` (in `causal_graph_sandbox/client.py`) speaks the OpenEnv tool protocol.

At reset time, the environment:
1. Samples a ground-truth DAG (sometimes with hidden confounders).
2. Builds an SEM from that DAG.
3. Generates and caches one observational dataset for the episode.
4. Clears belief graph, history, budgets, step counter.

```python
from causal_graph_sandbox import CausalGraphEnv

with CausalGraphEnv(base_url="http://localhost:8000").sync() as env:
    obs = env.reset()
```

### 3. Loop: ask the agent, call one tool, update the prompt

The typical control loop is:
1. Call `get_status` to fetch current episode state (belief edges, remaining budget, step count).
2. Decide a next action (LLM output).
3. Call exactly one tool (`observe` or `intervene` or `add_edge` etc.).
4. Append the tool result into the running prompt/context.
5. Repeat until done or you choose to submit.

Pseudo-code:

```python
done = False
while not done:
    status = env.call_tool("get_status")
    # LLM decides next tool call based on status + prior results...
    result = env.call_tool("observe", variable="X0")
    done = status.get("done", False)

final = env.call_tool("submit_graph")
```

### 4. What each tool does internally

Implementation: `causal_graph_sandbox/server/causal_environment.py`

- `observe(Xi)` uses the cached observational data for the episode and returns summary stats and correlations for `Xi`.
- `intervene(Xi=v)` generates interventional samples under `do(Xi=v)` and compares interventional means to observational means.
- `add_edge(Xi -> Xj)` updates the belief graph only if the result remains a DAG (cycles are rejected).
- `submit_graph()` ends the episode, computes metrics (SHD/F1), and returns terminal reward plus step-cost totals.

### 5. Terminal evaluation and reward

At `submit_graph()` time:
- The belief graph is compared against the observed ground truth (hidden confounder nodes are excluded from the metric graphs).
- Metrics are computed (SHD, precision/recall/F1).
- Terminal reward is computed from accuracy, efficiency, and confounder detection components.
- Step costs are reported separately as `step_cost_total`.


## Quick Start

### Run the server

The server is an OpenEnv HTTP server created in `causal_graph_sandbox/server/app.py`.

```bash
uvicorn causal_graph_sandbox.server.app:app --host 0.0.0.0 --port 8000
```

Notes:
- The environment currently runs with `max_concurrent_envs=1` by default (see concurrency section).
- If you see `ModuleNotFoundError: openenv`, install the OpenEnv dependency in the same venv where you run `uvicorn`.

### Call tools from a Python client

```python
from causal_graph_sandbox import CausalGraphEnv

with CausalGraphEnv(base_url="http://localhost:8000").sync() as env:
    obs = env.reset()

    env.call_tool("observe", variable="X0")
    env.call_tool("intervene", variable="X0", value=5.0)
    env.call_tool("add_edge", source="X0", target="X1")
    result = env.call_tool("submit_graph")

    print(result["metrics"])
    print("final_reward:", result["final_reward"])
    print("step_cost_total:", result.get("step_cost_total"))
```


## Environment Tools (Action Space)

The agent interacts by calling tools (not by sending an OpenAI Gym-style numeric action).

Implementation: `causal_graph_sandbox/server/causal_environment.py`

### `observe(variable: str)`

Returns:
- A sample of values for that variable (from cached observational data for the episode).
- Mean/std of the variable.
- Correlations of that variable with all other observed variables.

Reward / cost:
- `step_reward` is typically negative (default `observe_cost=-0.1`).

Why it exists:
- Correlation is a cheap hint about structure but cannot resolve directionality or confounding.

### `intervene(variable: str, value: float)`

Runs a do-intervention `do(variable=value)` by forcing the variable and generating interventional samples.

Returns:
- For each other variable: observational mean, interventional mean, difference, and `likely_causal` flag.

Important details:
- `likely_causal` uses a noise-aware threshold: `abs(diff) > 3 * noise_std`.
- Interventions consume `intervention_budget`.

Reward / cost:
- `step_reward` is typically negative (default `intervene_cost=-1.0`).

Interpretation tip:
- `likely_causal=true` means intervening on X changed Y, but the effect may be indirect (X -> Z -> Y).

### `add_edge(source: str, target: str)`

Adds a directed edge `source -> target` to the belief graph, but only if it keeps the graph acyclic.

Key properties:
- No ground-truth correctness signal is returned here (no oracle). The environment does not tell you whether the edge is correct at the time you add it.
- Cycle prevention: if adding the edge would create a cycle, the edge is rejected and a cycle penalty is applied.

Reward / cost:
- A small fixed step cost is applied (currently `-0.05`).

### `remove_edge(source: str, target: str)`

Removes an edge from the belief graph if present.

Reward / cost:
- No explicit step reward is returned by default; use it as a corrective tool.

### `hypothesize_confounder(affected_nodes: str)`

Records a hypothesis that a hidden confounder affects the given observed nodes (comma-separated string, e.g. `"X0,X2"`).

Reward / cost:
- `step_reward` is negative (currently `-0.5`).
- Whether the hypothesis was correct is evaluated at submission time via the terminal confounder component.

### `submit_graph()`

Ends the episode and evaluates the belief graph against the observed ground truth.

Returns:
- `metrics` including SHD and edge precision/recall/F1.
- `final_reward` (terminal reward only, normalized to a roughly 0..1-ish scale).
- `step_cost_total` (sum of step costs accrued during the episode; usually negative).
- `your_graph` and `true_graph` edge lists.

This split (`final_reward` vs `step_cost_total`) is intentional:
- Step costs are for shaping behavior (discourage infinite actions).
- Terminal reward is for quality of the submitted solution.


## Reward System (How Scores Are Computed)

Implementation: `causal_graph_sandbox/reward/reward_calculator.py`

The environment maintains an internal running total `_episode_reward` while tools are used. That running total is primarily step costs (negative) and penalties (e.g. cycles).

At submission time, the environment computes a terminal reward from three components:
1. **Accuracy**: Based on Structural Hamming Distance (SHD).
2. **Efficiency**: Based on number of interventions used.
3. **Confounder detection**: Bonus/penalty depending on whether the episode truly had hidden confounders and whether the agent hypothesized them.

These components are combined with weights from `EnvironmentConfig.reward_weights` and then normalized by an estimated maximum possible terminal score.

Important behavior to understand:
- It is normal for `step_reward` to be negative on many steps.
- `final_reward` is the terminal quality score; `step_cost_total` explains how expensive the episode was.

### Default reward parameters (high-level)

Source: `causal_graph_sandbox/config.py`

- Observe cost: `observe_cost = -0.1`
- Intervene cost: `intervene_cost = -1.0`
- Cycle penalty: `cycle_penalty = -5.0`
- Accuracy rewards: `max_accuracy_reward`, `shd_penalty_per_unit`
- Efficiency: `max_efficiency_reward - 2 * n_interventions`
- Confounders: correct/false positive/false negative constants

Practical implication:
- Many interventions are expensive twice: once via step costs and once via the efficiency component.


## DAG Generation (Ground Truth Graph)

Implementation: `causal_graph_sandbox/graph_generator/dag_generator.py`

Each episode samples a graph from a curriculum distribution:
- `simple`: fewer nodes, motif-like structure, no confounder by default
- `medium`: more nodes, may include confounder
- `complex`: more nodes, higher probability of confounder

Graphs are built from:
- Random DAGs with a fixed topological ordering (edges only from lower index to higher index).
- Motif graphs (chain, fork, collider, diamond, etc.) optionally augmented with extra nodes.

Hidden confounders:
- Added as nodes named `U0`, `U1`, ...
- Marked as `observed=False`
- Connected as parents of multiple observed nodes.

Observed ground truth:
- Environment evaluation uses the subgraph induced by `observed=True` nodes.
- Confounders exist in the SEM but are excluded from the observed dataset columns.


## Data Generation (SEM Simulator)

Implementation: `causal_graph_sandbox/graph_generator/structural_equations.py`

The Structural Equation Model (SEM) generates data from the ground-truth DAG.

Two main data modes:

### Observational data

Generated once per episode at reset and cached:
- Used for `observe()` correlations and summary statistics.

### Interventional data

Generated on demand:
- `intervene(X=value)` forces `X` and samples downstream variables accordingly.
- The environment compares interventional means against observational means to compute differences.

Noise and thresholds:
- `noise_std` controls the SEM noise injected into generated data.
- `likely_causal` is computed using a noise-aware threshold: `3 * noise_std`.


## Metrics and Terminology

### Agent
The decision-maker (typically an LLM) that chooses tools and builds the belief graph.

### Episode
One full causal discovery task instance: a sampled ground-truth DAG + SEM + budgets, ending at `submit_graph()` or a step limit.

### Step / Step Count
The environment increments a step counter on each tool call. Episodes can end automatically when the step limit is reached.

### Belief Graph
The agent's current hypothesis graph (the edges added via `add_edge`). This is what gets evaluated at `submit_graph()`.

### Ground Truth Graph
The hidden DAG sampled for the episode. It may include hidden confounders (`U*`) and observed nodes (`X*`).

### Observed Ground Truth
The subgraph of the ground truth induced by observed variables only. Metrics (SHD, F1) are computed on this graph.

### DAG
Directed Acyclic Graph: a directed graph with no directed cycles. Causal graphs must be DAGs.

### SEM
Structural Equation Model: a generative model that defines each variable as a function of its parents plus noise.

### Observational vs Interventional
- Observational: passively sampled from the SEM without forcing any variable.
- Interventional: sampled after applying a do-operation `do(X=value)` that breaks incoming causes into `X`.

### Intervention Budget
Maximum number of `intervene()` calls allowed in an episode.

### Correlation
A statistical association (e.g. Pearson correlation). Correlation does not establish direction or rule out confounding.

### Confounder
A hidden common cause that makes two observed variables correlated even if neither causes the other.

### Motif
A small canonical causal pattern (chain, fork, collider, diamond, etc.) used to seed some generated graphs.

### Curriculum
A mixture over difficulty levels (simple/medium/complex) that controls node count and confounder probability.

### SHD (Structural Hamming Distance)
Number of edge edits needed to transform the predicted graph into the true graph. Lower is better.

### Edge Precision / Recall / F1
Computed on the set of directed edges (over observed nodes only).

### MCP Tool
The interaction primitive exposed by this environment. Instead of a generic `step(action)`, the agent calls a named tool like `observe` or `intervene` with structured arguments.


## Concurrency and Sessions

The environment stores episode state on the instance (`self._sem`, `self._proposed_graph`, etc.).

Because of that, it is not safe to run multiple concurrent sessions against a single environment instance without refactoring to isolate per-session state.

Current behavior:
- `CausalDiscoveryEnvironment.SUPPORTS_CONCURRENT_SESSIONS = False`
- Server defaults `MAX_CONCURRENT_ENVS` to `1` and forces it to `1` when the environment is not concurrency-safe.

Implementation: `causal_graph_sandbox/server/app.py`


## Training (GRPO Notebook)

Notebook: `training/train_grpo.ipynb`

High-level flow:
1. Generate prompts from synthetic graphs and SEM samples.
2. (Optional) Run a short SFT warm-start on synthetic expert tool calls.
3. Train an LLM with GRPO (TRL) using a reward function.
4. Evaluate held-out graphs.

Important note:
- Make sure your reward function is grounded in environment interaction (otherwise the model learns to game formatting/action tokens instead of causal reasoning).

SFT warm-start details:
- Config lives in `training/grpo_config.yaml` under the `sft:` block (`enabled: true/false`).
- Synthetic SFT data builder: `training/sft_dataset_builder.py`


## Inference Loop (Ollama)

Script: `inference_ollama.py`

What it does:
- Runs an autonomous tool-using loop: prompt -> model -> parse action -> call tool -> append result -> repeat -> submit.
- Tracks observed correlations and prints them in the prompt so the model can plan.

Outputs:
- A step-by-step log (you can redirect stdout to a file).
- Final graphs saved as images when plotting is enabled.


## Repo Layout

```
causal-graph-sandbox/
  causal_graph_sandbox/
    server/
      app.py
      causal_environment.py
    graph_generator/
      dag_generator.py
      structural_equations.py
    reward/
      reward_calculator.py
    utils/
      graph_metrics.py
  training/
    train_grpo.ipynb
    prompt_template.py
    reward_functions.py
    dataset_builder.py
  demo/
  tests/
```
