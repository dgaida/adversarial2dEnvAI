import pytest

from custom_grid_env import Action
from custom_grid_env.actions import ACTION_DELTAS, PERPENDICULAR
from custom_grid_env.env import CustomGridEnv


def test_action_values_match_action_space():
    assert [int(a) for a in Action] == [0, 1, 2, 3]
    assert [a.name for a in Action] == ["LEFT", "DOWN", "RIGHT", "UP"]
    env = CustomGridEnv()
    assert env.action_space.n == len(Action)
    env.close()


def test_perpendicular_directions_are_perpendicular():
    for action, sides in PERPENDICULAR.items():
        for side in sides:
            d_row, d_col = ACTION_DELTAS[action]
            s_row, s_col = ACTION_DELTAS[side]
            assert d_row * s_row + d_col * s_col == 0


def test_move_entity_uses_action_deltas():
    env = CustomGridEnv(slip_probability=0.0)
    env.reset(seed=0)
    # (1, 1) has no walls around it in the default layout.
    for action, (d_row, d_col) in ACTION_DELTAS.items():
        assert env._move_entity([1, 1], action) == [1 + d_row, 1 + d_col]
    env.close()


def test_step_accepts_action_and_int_alike():
    results = []
    for action in (Action.DOWN, 1):
        env = CustomGridEnv(slip_probability=0.0)
        env.reset(seed=0)
        _, _, _, _, info = env.step(action)
        results.append((list(env.agent_pos), info["intended_action"]))
        env.close()
    assert results[0] == results[1] == ([1, 2], "down")


def test_invalid_action_raises_without_changing_state():
    env = CustomGridEnv(slip_probability=0.0)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(4)
    assert env.agent_pos == [0, 2]
    assert env.step_count == 0
    assert env.current_turn == 0
    env.close()
