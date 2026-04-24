import json
import re
import requests
import sys
import time
from typing import Dict, Any, Optional
sys.stdout.reconfigure(encoding='utf-8')

from causal_graph_sandbox import CausalGraphEnv
from training.prompt_template import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE    
import networkx as nx
from demo.visualization import plot_dag

# Ollama API Configuration
OLLAMA_URL = "http://nav0357:19434/api/generate"
DEFAULT_MODEL = "qwen3:14b"  # Excellent at logical reasoning and tool use
ENV_URL = "http://localhost:8888"


def query_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Send a prompt to the local Ollama instance and get the response."""
    payload = {
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.2, # Low temperature for more logical reasoning
            "seed": 42
        },
        "think": False
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.ConnectionError:
        print(f"\n❌ Error: Could not connect to Ollama at {OLLAMA_URL}")
        print("Please ensure Ollama is running (https://ollama.com/)")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Ollama API Error: {e}")
        return ""


def parse_action(completion: str) -> Optional[Dict[str, Any]]:
    """Extract action JSON from LLM completion text."""
    def normalize_json(action: Dict[str, Any]) -> bool:
        if "action" in action and "action_type" not in action:
            action["action_type"] = action.pop("action")
        elif "type" in action and "action_type" not in action:
            action["action_type"] = action.pop("type")
        if "action_type" not in action:
            return False
        if "from" in action and "source" not in action:
            action["source"] = action.pop("from")
        if "to" in action and "target" not in action:
            action["target"] = action.pop("to")
        return action["action_type"] in ["observe", "intervene", "add_edge", "remove_edge", "hypothesize_confounder", "submit_graph", "get_status"]

    # Try markdown JSON blocks
    for block in re.findall(r'```(?:json)?\s*(\{.*?\})\s*```', completion, re.DOTALL):
        try:
            action = json.loads(block)
            if isinstance(action, dict) and normalize_json(action):
                return action
        except json.JSONDecodeError:
            pass

    # Try <action> tags
    match = re.search(r'<action>\s*(\{.*?\})\s*</action>', completion, re.DOTALL)
    if match:
        try:
            action = json.loads(match.group(1))
            if isinstance(action, dict) and normalize_json(action):
                return action
        except json.JSONDecodeError:
            pass

    # Try finding any dictionary-like string
    for match in re.finditer(r'\{[^{}]+\}', completion):
        try:
            action = json.loads(match.group(0))
            if isinstance(action, dict) and normalize_json(action):
                return action
        except json.JSONDecodeError:
            pass
            
    # Try tool call format like intervene(variable="X0", value=5.0)
    tool_match = re.search(r'(\w+)\((.*?)\)', completion)
    if tool_match:
        tool_name = tool_match.group(1)
        args_str = tool_match.group(2)
        if tool_name in ["observe", "intervene", "add_edge", "remove_edge", 
                         "hypothesize_confounder", "submit_graph", "get_status"]:
            
            # Simple heuristic parsing for args
            action = {"action_type": tool_name}
            if "variable" in args_str:
                var_match = re.search(r'variable=[\'"]([^\'"]+)[\'"]', args_str)
                if var_match: action["variable"] = var_match.group(1)
            if "value" in args_str:
                val_match = re.search(r'value=([0-9.-]+)', args_str)
                if val_match: action["value"] = float(val_match.group(1))
            if "source" in args_str:
                src_match = re.search(r'source=[\'"]([^\'"]+)[\'"]', args_str)
                if src_match: action["source"] = src_match.group(1)
            if "target" in args_str:
                tgt_match = re.search(r'target=[\'"]([^\'"]+)[\'"]', args_str)
                if tgt_match: action["target"] = tgt_match.group(1)
            if "affected_nodes" in args_str:
                nodes_match = re.search(r'affected_nodes=[\'"]([^\'"]+)[\'"]', args_str)
                if nodes_match: action["affected_nodes"] = nodes_match.group(1)
                
            return action

    return None


def run_inference_loop():
    print(f"🚀 Starting Autonomous Causal Discovery with Ollama ({DEFAULT_MODEL})")
    print(f"Connecting to environment at {ENV_URL}...")
    
    try:
        with CausalGraphEnv(base_url=ENV_URL).sync() as env:
            print("✅ Connected to environment.")
            
            # Reset environment
            obs = env.reset(seed=48)
            
            print("\n📊 Initial Values of All Variables (Before Step 1):")
            try:
                # The MCP client might strip metadata from reset(), so we fetch it via get_status
                status = env.call_tool("get_status")
                initial_data = status.get("initial_sample_data", {})
                if initial_data:
                    for var, vals in initial_data.items():
                        print(f"  - {var}: Initial Sample Values = {[round(v, 3) for v in vals]}")
                else:
                    print("  (Initial values not found in get_status)")
            except Exception as e:
                print(f"  (Could not fetch initial values: {e})")
            
            # Action history to provide context to the LLM
            action_history = []

            # Track discovered correlations across observe() calls so we can show a real table
            # in the prompt instead of a placeholder.
            known_pair_corrs = {}  # (a,b) sorted tuple -> corr float
            
            # The agent loop
            step = 1
            max_steps = 50
            done = False
            graph_submitted = False
            
            while not done and step <= max_steps:
                print(f"\n{'-'*50}")
                print(f"🔄 STEP {step}")
                print(f"{'-'*50}")
                
                # 1. Fetch current status from the environment
                status = env.call_tool("get_status")
                variables = status.get("variables", [])
                budget = status.get("budget_remaining", 0)
                edges = status.get("belief_graph_edges", [])
                confounders = status.get("confounder_hypotheses", [])
                done = status.get("done", False)
                
                if done:
                    print("🏁 Episode finished.")
                    break
                    
                # Format history for prompt
                history_str = "\n".join([f"Step {h['step']}: {h['action']} -> {h['result']}" for h in action_history[-5:]])
                if not history_str:
                    history_str = "(none yet)"
                    
                # 2. Build a correlation summary from observe() results so far.
                if known_pair_corrs:
                    items = sorted(
                        known_pair_corrs.items(),
                        key=lambda kv: abs(kv[1]),
                        reverse=True,
                    )
                    lines = [f"  {a} <-> {b}: {c:+.3f}" for (a, b), c in items[:25]]
                    correlations_str = "\n".join(lines)
                else:
                    correlations_str = "(Discover correlations by observing variables)"
                
                # 3. Build the prompt
                prompt = USER_PROMPT_TEMPLATE.format(
                    variables=", ".join(variables),
                    step=step,
                    max_steps=max_steps,
                    budget_remaining=budget,
                    belief_edges=edges if edges else "(empty)",
                    confounder_hypotheses=confounders if confounders else "none",
                    correlations=correlations_str,
                    action_history=history_str
                )
                
                print(f"\n📝 PROMPT (Step {step}):\n{'-'*40}\n{prompt}\n{'-'*40}")
                
                print(f"🧠 Thinking... (Querying Ollama)")
                start_time = time.time()
                llm_response = query_ollama(prompt)
                elapsed = time.time() - start_time
                
                print(f"⏱️  Ollama replied in {elapsed:.1f}s:")
                print(f"\n{llm_response}\n")
                
                # 4. Parse action
                action = parse_action(llm_response)
                
                if not action or "action_type" not in action:
                    print("⚠️ Failed to parse a valid action from the response. Retrying...")
                    action_history.append({"step": step, "action": "INVALID_OUTPUT", "result": "Failed to parse action JSON."})
                    step += 1
                    continue
                    
                action_type = action.pop("action_type")
                print(f"🛠️  Executing Tool: {action_type} with args: {action}")
                
                # 5. Execute action in environment
                try:
                    result = env.call_tool(action_type, **action)
                    print(f"📊 Action Result Message: {result.get('message', 'Success')}")
                    
                    if "step_reward" in result:
                        print(f"💰 Step Reward: {result['step_reward']}")
                        
                    if action_type == "intervene" and "effects_on_other_variables" in result:
                        print("📈 Intervention Effects (Initial vs Reflected):")
                        for var, effects in result["effects_on_other_variables"].items():
                            obs_mean = effects.get('observational_mean', 'N/A')
                            int_mean = effects.get('interventional_mean', 'N/A')
                            diff = effects.get('difference', 'N/A')
                            print(f"  - {var}: Initial Mean = {obs_mean}, Reflected Mean = {int_mean}, Difference = {diff}")
                            
                    if action_type == "observe" and "mean" in result:
                        print(f"👀 Observation ({result.get('variable')}): Initial Mean = {result.get('mean'):.3f}")

                    print(f"📄 Full Environment Data:\n{json.dumps(result, indent=2)}")
                    
                    if action_type == "submit_graph":
                        graph_submitted = True
                        print(f"\n🏆 Final Reward: {result.get('final_reward')}")
                        print(f"📈 Metrics: {json.dumps(result.get('metrics', {}), indent=2)}")
                        
                        # Plot the graphs
                        print("\n📊 Plotting True Graph and Agent's Graph...")
                        try:
                            # Build True Graph
                            G_true = nx.DiGraph()
                            G_true.add_nodes_from(variables)
                            G_true.add_edges_from(result.get('true_graph', []))
                            
                            # Build Agent Graph
                            G_agent = nx.DiGraph()
                            G_agent.add_nodes_from(variables)
                            G_agent.add_edges_from(result.get('your_graph', []))
                            
                            # Plot them (saving to file to avoid blocking execution, or displaying)
                            plot_dag(G_true, title="Ground Truth Graph", save_path="true_graph.png")
                            plot_dag(G_agent, title="Agent's Proposed Graph", save_path="agent_graph.png")
                            print("📸 Saved visualizations to 'true_graph.png' and 'agent_graph.png'")
                        except Exception as plot_err:
                            print(f"⚠️ Could not plot graphs: {plot_err}")
                            
                        done = True
                        break
                        
                    # Save to history with the full result data so the LLM can see correlations and effects
                    # We remove 'message' to save context space if there's actual data
                    result_data = dict(result)
                    if len(result_data) > 1 and 'message' in result_data:
                        del result_data['message']
                        
                    action_history.append({
                        "step": step, 
                        "action": f"{action_type}({action})", 
                        "result": json.dumps(result_data)
                    })

                    # Update known correlation table from observe() results.
                    if action_type == "observe" and isinstance(result, dict):
                        var = result.get("variable")
                        corrs = result.get("correlations")
                        if isinstance(var, str) and isinstance(corrs, dict):
                            for other, corr_val in corrs.items():
                                if not isinstance(other, str) or other == var:
                                    continue
                                try:
                                    c = float(corr_val)
                                except (TypeError, ValueError):
                                    continue
                                a, b = sorted((var, other))
                                known_pair_corrs[(a, b)] = c
                    
                except Exception as e:
                    error_msg = str(e)
                    print(f"❌ Tool execution failed: {error_msg}")
                    action_history.append({"step": step, "action": f"{action_type}({action})", "result": f"ERROR: {error_msg}"})
                
                step += 1
                
            if not graph_submitted:
                print("\n⚠️ Episode ended without 'submit_graph'. Submitting automatically...")
                try:
                    result = env.call_tool("submit_graph")
                    print(f"\n🏆 Final Reward: {result.get('final_reward')}")
                    print(f"📈 Metrics: {json.dumps(result.get('metrics', {}), indent=2)}")
                    
                    print("\n📊 Plotting True Graph and Agent's Graph...")
                    G_true = nx.DiGraph()
                    G_true.add_nodes_from(variables)
                    G_true.add_edges_from(result.get('true_graph', []))
                    
                    G_agent = nx.DiGraph()
                    G_agent.add_nodes_from(variables)
                    G_agent.add_edges_from(result.get('your_graph', []))
                    
                    plot_dag(G_true, title="Ground Truth Graph", save_path="true_graph.png")
                    plot_dag(G_agent, title="Agent's Proposed Graph", save_path="agent_graph.png")
                    print("📸 Saved visualizations to 'true_graph.png' and 'agent_graph.png'")
                except Exception as e:
                    print(f"❌ Failed to submit automatically: {e}")
                    
    except Exception as e:
        print(f"\n💥 Fatal Error: {e}")
        print(f"Make sure the environment server is running on {ENV_URL}")


if __name__ == "__main__":
    run_inference_loop()
