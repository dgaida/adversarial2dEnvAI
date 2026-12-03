import shutil

import numpy as np
import pytest

from custom_grid_env.interface import AgentInterface
from custom_grid_env.agents.adversarial_agents import MinimaxAgent
from custom_grid_env.agents.random_ghost_agent import RandomGhostAgent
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


def _play(seed, episodes=2, steps=12):
    """Plays random episodes and records everything that depends on randomness."""
    interface = AgentInterface(
        render=False,
        slip_probability=0.4,
        ghost_agent_class=RandomGhostAgent,
        pf_num_particles=50,
    )
    player = RandomPlayerAgent(interface.get_action_space())
    trace = []
    for episode in range(episodes):
        # Only the first reset is seeded; later episodes continue the streams.
        obs = interface.reset(seed=seed if episode == 0 else None)
        for _ in range(steps):
            if interface.is_terminated():
                break
            np.random.seed(episode)  # the global NumPy state must not matter
            obs, reward, done, info = interface.step(player.get_action(obs))
            trace.append(
                (
                    list(interface.env.agent_pos),
                    list(interface.env.ghost_pos),
                    reward,
                    info["actual_action"],
                    info["estimated_pos"]["cell_pos"],
                    [list(p) for p in interface.pf.get_particles()],
                )
            )
    interface.close()
    return trace


def test_reset_seed_makes_runs_reproducible():
    first = _play(seed=7)
    assert first == _play(seed=7)
    assert first != _play(seed=8)
