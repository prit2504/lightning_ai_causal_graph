import asyncio
from causal_graph_sandbox import CausalGraphEnv

def main():
    print("Connecting to Causal Graph Sandbox server...")
    
    # Connect to the local server
    with CausalGraphEnv(base_url="http://localhost:8888").sync() as env:
        print("\n1. Resetting environment...")
        env.reset(seed=42)
        
        print("\n2. Discovering available tools...")
        tools = env.list_tools()
        print(f"   Found tools: {[t.name for t in tools]}")
        
        print("\n3. Fetching environment status...")
        status = env.call_tool("get_status")
        variables = status.get("variables", [])
        
        print(f"   Variables in graph: {variables}")
        
        if not variables:
            print("No variables found. Exiting.")
            return

        var_to_test = variables[0]
        
        print(f"\n3. Testing 'observe' tool on {var_to_test}...")
        obs_result = env.call_tool("observe", variable=var_to_test)
        print(f"   Mean of {var_to_test}: {obs_result.get('mean')}")
        
        print(f"\n4. Testing 'intervene' tool: do({var_to_test} = 5.0)...")
        int_result = env.call_tool("intervene", variable=var_to_test, value=5.0)
        print("   Effects on other variables:")
        for v, effects in int_result.get("effects_on_other_variables", {}).items():
            print(f"     - {v}: diff={effects['difference']}, likely_causal={effects['likely_causal']}")

        print("\n5. Testing 'get_status' tool...")
        status = env.call_tool("get_status")
        print(f"   Budget remaining: {status.get('budget_remaining')}")
        print(f"   Current reward: {status.get('episode_reward')}")

    print("\n✅ Server test complete!")

if __name__ == "__main__":
    main()
