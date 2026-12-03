import pytest
import gymnasium as gym
import numpy as np
from custom_grid_env.agents.q_learning_agent import QLearningAgent


def test_q_learning_init():
    action_space = gym.spaces.Discrete(4)
    agent = QLearningAgent(action_space)
    assert agent.alpha == 0.1
    assert agent.gamma == 0.9
    assert agent.epsilon == 0.1
    assert isinstance(agent.q_table, dict)


def test_q_learning_update():
    action_space = gym.spaces.Discrete(4)
    agent = QLearningAgent(
        action_space, alpha=1.0, gamma=0.9
    )  # alpha=1.0 to see full change

    state = (0, 0)
    action = 1
    reward = 10.0
    next_state = (0, 1)

    # Pre-set some value for next state
    agent.q_table[next_state] = np.array([0, 0, 100, 0])  # Best next Q is 100

    agent.update(state, action, reward, next_state, False)

    # Q(s,a) = 0 + 1.0 * (10 + 0.9 * 100 - 0) = 100
    assert agent.q_table[state][action] == 100.0


def test_q_learning_get_value():
    action_space = gym.spaces.Discrete(4)
    agent = QLearningAgent(action_space)
    state = (1, 1)
    agent.q_table[state] = np.array([5, 10, 2, 8])
    assert agent.get_value(state) == 10.0
    assert agent.get_best_action(state) == 1


def test_q_learning_action():
    action_space = gym.spaces.Discrete(4)
    agent = QLearningAgent(action_space, epsilon=0.0)  # Deterministic
    state = (2, 2)
    agent.q_table[state] = np.array([0, 50, 0, 0])

    obs = {"agent_pos": [2, 2]}
    assert agent.get_action(obs) == 1


def test_q_learning_action_perceived_pos():
    action_space = gym.spaces.Discrete(4)
    agent = QLearningAgent(action_space, epsilon=0.0)
    agent.perceived_agent_pos = (1, 1)
    agent.q_table[(1, 1)] = np.array([0, 0, 10, 0])

    obs = {"agent_pos": [2, 2]}  # different from perceived
    assert agent.get_action(obs) == 2


def test_q_learning_action_env_pos():
    class DummyEnv:
        def __init__(self):
            self.agent_pos = [3, 3]

    action_space = gym.spaces.Discrete(4)
    env = DummyEnv()
    agent = QLearningAgent(action_space, env=env, epsilon=0.0)
    agent.q_table[(3, 3)] = np.array([100, 0, 0, 0])

    obs = {"agent_pos": [2, 2]}  # different
    assert agent.get_action(obs) == 0


def test_q_learning_action_epsilon_exploration():
    action_space = gym.spaces.Discrete(4)
    # 100% exploration
    agent = QLearningAgent(action_space, epsilon=1.0)
    obs = {"agent_pos": [2, 2]}
    actions = [agent.get_action(obs) for _ in range(100)]
    assert any(a != 0 for a in actions)


def test_q_learning_update_done():
    action_space = gym.spaces.Discrete(4)
    agent = QLearningAgent(action_space, alpha=1.0)
    state = (0, 0)
    action = 1
    reward = 5.0
    next_state = (0, 1)

    agent.update(state, action, reward, next_state, done=True)
    assert agent.q_table[state][action] == 5.0


def test_q_learning_action_without_position_raises():
    # Regression: the Q-learning notebook created the agent without env and the
    # environment's observation has no "agent_pos", which raised a bare KeyError.
    action_space = gym.spaces.Discrete(4)
    agent = QLearningAgent(action_space, epsilon=0.0)

    with pytest.raises(ValueError, match="env=interface.env"):
        agent.get_action({"current_cell": {}})


def test_q_learning_seed_makes_exploration_reproducible():
    def actions(seed):
        agent = QLearningAgent(gym.spaces.Discrete(4), epsilon=0.5, seed=seed)
        np.random.seed(seed + 1)  # the global NumPy state must not matter
        return [agent.get_action({"agent_pos": [0, 0]}) for _ in range(50)]

    assert actions(0) == actions(0)
    assert actions(0) != actions(1)
    assert set(actions(0)) == {0, 1, 2, 3}
