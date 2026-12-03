import shutil

import pytest

from custom_grid_env.interface import AgentInterface
from custom_grid_env.agents.adversarial_agents import MinimaxAgent
from custom_grid_env.agents.random_player_agent import RandomPlayerAgent
from custom_grid_env import sensors
from custom_grid_env.sensors import DEFAULT_MODEL_PATH


def test_interface_loop():
    interface = AgentInterface(render=False, slip_probability=0.0)
    obs = interface.reset(seed=42)
    agent = RandomPlayerAgent(interface.get_action_space())

    # Run a few steps
    for _ in range(5):
        if interface.is_terminated():
            break
        action = agent.get_action(obs)
        obs, reward, done, info = interface.step(action)

    stats = interface.get_episode_stats()
    assert stats["steps"] > 0
    interface.close()


def test_interface_termination():
    interface = AgentInterface(render=False, slip_probability=0.0)
    interface.reset()

    # Force termination by setting agent pos to goal
    interface.env.agent_pos = [3, 1]
    # Any action should trigger goal reach
    obs, reward, done, info = interface.step(2)

    assert done is True
    assert interface.is_terminated() is True
    assert interface.get_episode_stats()["reached_goal"] is True
    interface.close()


def test_interface_ghost_agent_class_receives_env():
    # Regression: agents that need the environment crashed when passed as
    # ghost_agent_class, while set_ghost_agent() worked.
    interface = AgentInterface(
        render=False, slip_probability=0.0, ghost_agent_class=MinimaxAgent
    )
    interface.reset(seed=0)

    assert interface._ghost_agent.env is interface.env
    interface.step(2)  # agent moves, then the minimax ghost moves
    interface.close()


def test_interface_vision_model_path(monkeypatch, tmp_path):
    # Hide the shipped default so that a loaded model proves the given path is used.
    own_model = tmp_path / "own_model.keras"
    shutil.copy(DEFAULT_MODEL_PATH, own_model)
    monkeypatch.setattr(sensors, "DEFAULT_MODEL_PATH", str(tmp_path / "missing.keras"))

    interface = AgentInterface(render=False, vision_model_path=str(own_model))
    assert interface.vision_sensor.model is not None
    interface.close()


def test_interface_vision_model_path_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        AgentInterface(render=False, vision_model_path=str(tmp_path / "missing.keras"))
