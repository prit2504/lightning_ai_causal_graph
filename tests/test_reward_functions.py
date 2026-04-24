from training.reward_functions import (
    _extract_json_actions,
    _extract_replay_actions,
    _observe_shaping,
    action_schema_reward,
    causal_discovery_reward,
)


def test_extract_json_actions_from_action_block():
    text = "<thinking>hi</thinking><action>{\"action_type\":\"observe\",\"variable\":\"X0\"}</action>"
    actions = _extract_json_actions(text)
    assert actions == [{"action_type": "observe", "variable": "X0"}]


def test_action_schema_reward_requires_single_action():
    ok = "<action>{\"action_type\":\"observe\",\"variable\":\"X0\"}</action>"
    bad = (
        "<action>{\"action_type\":\"observe\",\"variable\":\"X0\"}</action>"
        "<action>{\"action_type\":\"observe\",\"variable\":\"X1\"}</action>"
    )
    assert action_schema_reward([ok])[0] == 1.0
    assert action_schema_reward([bad])[0] == -1.0


def test_extract_replay_actions_from_prompt():
    prompt = """
Episode seed: 7

[Replay actions JSON]
```json
{"replay_actions":[{"action_type":"observe","variable":"X0"}]}
```
""".strip()
    actions = _extract_replay_actions(prompt)
    assert actions == [{"action_type": "observe", "variable": "X0"}]


def test_causal_discovery_reward_replays_mid_episode_state():
    prompt = """
Current episode state:
- Variables: X0, X1
- Step: 1/10

Correlations between variables:
Episode seed: 123

[Replay actions JSON]
```json
{"replay_actions":[{"action_type":"observe","variable":"X0"}]}
```
""".strip()

    completion = "<action>{\"action_type\":\"observe\",\"variable\":\"X1\"}</action>"
    reward = causal_discovery_reward([completion], prompts=[prompt])[0]
    assert -1.0 <= reward <= 1.0
    assert reward != -1.0


def test_observe_shaping_ignores_self_correlation():
    result = {"variable": "X0", "correlations": {"X0": 1.0, "X1": 0.0, "X2": 0.0}}
    shaping = _observe_shaping(result)
    assert 0.0 < shaping < 0.05
