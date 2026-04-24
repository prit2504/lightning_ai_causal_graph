"""
Client for connecting to the Causal Graph Sandbox environment.
"""
from openenv.core.mcp_client import MCPToolClient


class CausalGraphEnv(MCPToolClient):
    """Client for the Causal Graph Sandbox environment.

    Provides tool-calling interface for causal discovery:
    - list_tools(): Discover available tools
    - call_tool("observe", variable="X0"): Observe a variable
    - call_tool("intervene", variable="X0", value=5.0): Do-calculus intervention
    - call_tool("add_edge", source="X0", target="X1"): Propose causal edge
    - call_tool("submit_graph"): Submit final graph for evaluation

    Example:
        >>> with CausalGraphEnv(base_url="http://localhost:8000") as env:
        ...     env.reset()
        ...     tools = env.list_tools()
        ...     result = env.call_tool("observe", variable="X0")
        ...     result = env.call_tool("intervene", variable="X0", value=5.0)
        ...     result = env.call_tool("add_edge", source="X0", target="X1")
        ...     result = env.call_tool("submit_graph")
    """
    pass  # MCPToolClient provides all needed functionality
