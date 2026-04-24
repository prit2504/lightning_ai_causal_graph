"""
FastAPI application for the Causal Graph Sandbox environment.
"""
import os

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation

try:
    from .causal_environment import CausalDiscoveryEnvironment
except ImportError:
    from server.causal_environment import CausalDiscoveryEnvironment

# This environment stores episode state on the instance, so it is not safe to run
# multiple concurrent env sessions unless the env is refactored to isolate per-session state.
max_concurrent = int(os.getenv("MAX_CONCURRENT_ENVS", "1"))
if not getattr(CausalDiscoveryEnvironment, "SUPPORTS_CONCURRENT_SESSIONS", False):
    max_concurrent = 1

app = create_app(
    CausalDiscoveryEnvironment,
    CallToolAction,
    CallToolObservation,
    env_name="causal_graph_sandbox",
    max_concurrent_envs=max_concurrent,
)


def main():
    """Entry point: uv run --project . server"""
    import uvicorn
    port = int(os.getenv("OPENENV_PORT", "8000"))
    host = os.getenv("OPENENV_HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
