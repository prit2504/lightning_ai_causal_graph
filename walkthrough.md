# GRPO Training Pipeline — Step-by-Step Explanation

## 1. Dataset Format

The dataset has **one column**: `prompt` — a fully rendered chat string.

```python
dataset = [
    {"prompt": "<|im_start|>system\nYou are a causal discovery agent...<|im_end|>\n<|im_start|>user\nCurrent episode state:\n- Variables: X0, X1, X2...<|im_end|>\n"},
    {"prompt": "..."},   # another prompt
    ...                    # 1500+ prompts total
]
```

Each prompt is built by [dataset_builder.py](file:///c:/Prit/RL/causal_graph/training/dataset_builder.py) and contains:

### Prompt Structure

```
[System Message]
  You are a causal discovery agent. Your mission is to uncover...
  Available tools: observe, intervene, add_edge, submit_graph, ...
  CRITICAL STRATEGY RULES...
  Output your reasoning in <thinking> tags, then call exactly ONE tool.

[User Message]
  Current episode state:
  - Variables: X0, X1, X2, X3
  - Step: 0/50
  - Intervention budget remaining: 20
  - Your current belief graph edges: (empty)
  - Confounder hypotheses: none

  Correlations between variables:
  Episode seed: 42
    X0 <-> X1: +0.823
    X0 <-> X2: -0.156
    X1 <-> X2: +0.491

  Recent action history:
  (none yet - this is the start of the episode)
```

### Two Types of Prompts (50/50 mix)

| Type | % | What it looks like |
|------|---|-------------------|
| **Start of episode** | ~50% | Step 0, empty belief graph, no action history |
| **Mid-episode** | ~50% | Step 5-25, partially built graph, action history, replay block |

Mid-episode prompts include a machine-readable **replay block** so the reward function can reconstruct the exact environment state:

```
[Replay actions JSON]
```json
{"replay_actions":[
  {"action_type":"observe","variable":"X0"},
  {"action_type":"intervene","variable":"X0","value":5.0},
  {"action_type":"add_edge","source":"X0","target":"X1"}
]}
```
```

### How Prompts Are Generated

```mermaid
flowchart LR
    A[Generate 1500 random DAGs] --> B[Create SEM for each DAG]
    B --> C{Start or mid-episode?}
    C -->|Start| D[Build prompt at step 0]
    C -->|Mid| E[Run expert policy for N steps]
    E --> F[Build prompt at step N with history]
    D --> G[Apply chat template]
    F --> G
    G --> H[Final dataset: list of prompt strings]
```

---

## 2. Reward Functions — Min/Max Values

TRL's GRPOTrainer receives **4 separate reward functions**. Each scores every completion independently:

### Function 1: `format_reward` — Does it use the right XML tags?

| Condition | Score |
|-----------|-------|
| Has `<thinking>...</thinking>` | +0.3 |
| Has `<action>...</action>` | +0.3 |
| Contains valid JSON action | +0.4 |

> **Range: 0.0 to 1.0**

### Function 2: `action_schema_reward` — Is the JSON action valid?

| Condition | Score |
|-----------|-------|
| Exactly 1 action with valid type + required args | +1.0 |
| Anything else (no action, multiple actions, wrong args) | -1.0 |

> **Range: -1.0 to 1.0**

### Function 3: `length_penalty_reward` — Is it too long?

| Condition | Score |
|-----------|-------|
| ≤ 2000 chars | 0.0 |
| > 2000 chars | Linearly penalized up to -1.0 |

> **Range: -1.0 to 0.0**

### Function 4: `causal_discovery_reward` — Is the action actually good? (v3 fixed)

This is the **main reward**. It replays the environment state and applies the model's action:

| Action | Condition | Score (v3) |
|--------|-----------|------------|
| **observe** (new variable) | Proportional to informative correlations found | **+0.02 to +0.15** |
| **observe** (already observed) | Redundant | **-0.10** |
| **intervene** (new variable) | Proportional to causal effects discovered | **+0.15 to +0.50** |
| **intervene** (repeated same) | Redundant | **-0.20** |
| **add_edge** | Always positive (building the graph!) | **+0.30** |
| **hypothesize_confounder** | Good reasoning | **+0.10** |
| **submit_graph** | Environment's final_reward + 0.30 bonus | **+0.30 to ~+1.00** |
| Parse/replay failure | Soft penalty | **-0.30 to -0.50** |
| No JSON output at all | Harsh penalty | **-1.00** |

> **Range: -1.0 to 1.0**

### Overall Min/Max

TRL logs each reward function separately, but internally computes per-reward advantages. The model sees all 4 signals independently.

If you use `combined_reward` (for manual evaluation), the weighted formula is:

```
combined = 0.20 × format + 0.65 × causal_discovery + 0.10 × schema + 0.05 × length
```

| Scenario | format | schema | length | causal | **Combined** |
|----------|--------|--------|--------|--------|-------------|
| **Best case** | 1.0 | 1.0 | 0.0 | 1.0 | **+0.95** |
| **Good intervene** | 1.0 | 1.0 | 0.0 | 0.50 | **+0.63** |
| **Worst case** | 0.0 | -1.0 | -1.0 | -1.0 | **-0.80** |

---

## 3. How GRPO Training Works — Step by Step

```mermaid
flowchart TD
    A["1. Pick a prompt from dataset"] --> B["2. Generate N completions<br/>(num_generations=4)"]
    B --> C["3. Score each completion<br/>with ALL 4 reward functions"]
    C --> D["4. Compute advantages<br/>advantage_i = (r_i - mean) / std"]
    D --> E{"5. Is reward_std > 0?"}
    E -->|Yes| F["6. Compute policy gradient<br/>using advantages + KL penalty"]
    E -->|No| G["Skip (no learning signal)"]
    F --> H["7. Clip gradients (max_norm=1.0)"]
    H --> I["8. Accumulate gradients<br/>(4 steps before update)"]
    I --> J["9. Update LoRA weights"]
    J --> A
```

### Detailed walkthrough of ONE training step:

**Step 1: Pick a prompt**
```
"Current episode state:\n- Variables: X0, X1, X2\n- Step: 0/50\n..."
```

**Step 2: Generate 4 completions** (temperature=0.8)
```
Completion 1: <thinking>Observe X0 first.</thinking><action>{"action_type":"observe","variable":"X0"}</action>
Completion 2: <thinking>Let me intervene on X1.</thinking><action>{"action_type":"intervene","variable":"X1","value":5.0}</action>
Completion 3: <thinking>I'll observe X2.</thinking><action>{"action_type":"observe","variable":"X2"}</action>
Completion 4: I think I should look at X0 and X1. {"action_type":"observe","variable":"X0"}
```

**Step 3: Score each completion** (4 reward functions × 4 completions = 16 scores)

| Completion | format | schema | length | causal |
|------------|--------|--------|--------|--------|
| 1 (observe X0) | 1.0 | 1.0 | 0.0 | +0.085 |
| 2 (intervene X1) | 1.0 | 1.0 | 0.0 | +0.325 |
| 3 (observe X2) | 1.0 | 1.0 | 0.0 | +0.085 |
| 4 (bad format) | 0.4 | 1.0 | 0.0 | +0.085 |

**Step 4: Compute advantages** (per reward function)

For `causal_discovery_reward`:
```
rewards = [0.085, 0.325, 0.085, 0.085]
mean    = 0.145
std     = 0.104

advantage_1 = (0.085 - 0.145) / 0.104 = -0.577   ← observe is below average
advantage_2 = (0.325 - 0.145) / 0.104 = +1.731   ← intervene is ABOVE average ✅
advantage_3 = (0.085 - 0.145) / 0.104 = -0.577
advantage_4 = (0.085 - 0.145) / 0.104 = -0.577
```

**Step 5: The model learns**: "intervene was better than observe for this prompt" → increase probability of intervene-like outputs.

**Step 6: KL penalty** (beta=0.2) prevents the model from changing too fast from the base model.

**Step 7: Gradient clipping** (max_grad_norm=1.0) prevents explosive updates like the step-29 disaster.

**Step 8: Accumulate** 4 such steps before actually updating weights (gradient_accumulation_steps=4).

---

## 4. Key Insight: Why GRPO Needs Reward Variance

GRPO learns by **comparing** completions. If all 4 get the same reward (reward_std=0), the advantages are all zero and there's **no learning signal**.

This is why our v3 fixes matter:

| Before (v2) | After (v3) |
|------------|-----------|
| observe = +0.05, intervene = -0.80 | observe = +0.09, intervene = +0.33 |
| All 4 completions pick observe (safest) | Some pick observe, some intervene |
| reward_std = 0 (28% of steps) | More variety → reward_std > 0 more often |
| **No learning** | **Model can distinguish good vs better** |

---

## 5. Training Timeline

```
Step 1-15:    Warmup (learning_rate ramps from 0 → 2e-4)
Step 15-135:  Main training (cosine decay from 2e-4 → ~0)
Step 135-150: Fine-tuning (very low lr, stabilization)

Checkpoints saved at: 25, 50, 75, 100, 125, 150
```

Each step processes 1 prompt × 4 generations × 4 gradient accumulation = **16 completions** scored before one weight update. Total training: **150 × 16 = 2,400 completion evaluations**.
