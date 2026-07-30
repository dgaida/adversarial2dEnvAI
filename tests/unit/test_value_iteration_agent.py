from custom_grid_env.env import CustomGridEnv
from custom_grid_env.agents.value_iteration_agent import ValueIterationAgent


def test_value_iteration_agent_initialization():
    env = CustomGridEnv()
    agent = ValueIterationAgent(env.action_space, env=env)
    assert agent.env == env
    assert agent.action_space == env.action_space


def test_value_iteration_agent_get_action():
    env = CustomGridEnv(deterministic=True, use_ghost=False)
    # Set a specific goal
    goal_pos = (1, 1)
    env.set_goal(goal_pos)

    agent = ValueIterationAgent(env.action_space, env=env)
    obs, info = env.reset()

    # Starting at (0, 2), goal at (1, 1)
    # Possible path: (0, 2) -> (0, 1) -> (1, 1) or (0, 2) -> (1, 2) -> (1, 1)
    # Actions: 0 (left), 1 (down), 2 (right), 3 (up)

    action = agent.get_action(obs)
    assert action in [0, 1]  # Move left or down

    # Move to goal and check if it stays or handles it
    env.agent_pos = [1, 1]
    obs = env._get_obs()
    action = agent.get_action(obs)
    # Should probably stay (0) or some default
    assert action == 0


def test_value_iteration_agent_no_env():
    # 1. self.env is None, get_action should return 0, _find_goal should return None
    import gymnasium as gym

    action_space = gym.spaces.Discrete(4)
    agent = ValueIterationAgent(action_space, env=None)
    assert agent._find_goal() is None
    assert agent.get_action({}) == 0


def test_value_iteration_agent_get_value():
    env = CustomGridEnv(deterministic=True, use_ghost=False)
    goal_pos = (1, 1)
    env.set_goal(goal_pos)

    agent = ValueIterationAgent(env.action_space, env=env)

    # Initially self.V is None, self.get_value should calculate V and return the value at state (0, 2)
    val = agent.get_value((0, 2))
    assert val > 0.0 or val == 0.0  # V should be populated and accessible
    assert agent.V is not None
    assert agent._last_goal == goal_pos

    # If state is accessed again, it should return the calculated value
    val2 = agent.get_value((0, 2))
    assert val2 == val


def test_value_iteration_agent_get_value_no_goal():
    env = CustomGridEnv(deterministic=True, use_ghost=False)
    # Clear goals
    for r in range(env.rows):
        for c in range(env.cols):
            env.grid[r, c]["is_goal"] = False

    agent = ValueIterationAgent(env.action_space, env=env)
    assert agent._find_goal() is None
    # self.V remains None, get_value should return 0.0
    assert agent.get_value((0, 2)) == 0.0


def test_value_iteration_agent_perceived_pos():
    env = CustomGridEnv(deterministic=True, use_ghost=False)
    goal_pos = (1, 1)
    env.set_goal(goal_pos)

    agent = ValueIterationAgent(env.action_space, env=env)
    agent.perceived_agent_pos = (0, 2)
    obs, info = env.reset()

    # Env agent_pos can be something else, but it should use perceived position
    env.agent_pos = [2, 2]
    action = agent.get_action(obs)
    assert action in [0, 1]  # Based on starting at (0, 2) to (1, 1)
