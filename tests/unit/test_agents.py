import gymnasium as gym
from custom_grid_env.agents.chase_ghost_agent import ChaseGhostAgent
from custom_grid_env.agents.random_ghost_agent import RandomGhostAgent
from custom_grid_env.agents.random_player_agent import RandomPlayerAgent


def test_chase_ghost_agent():
    action_space = gym.spaces.Discrete(4)
    agent = ChaseGhostAgent(action_space)

    # Mock observation: agent is below ghost
    obs = {
        "agent_relative_pos": [2, 0],
        "neighbors": {
            "down": {"accessible": 1, "colour": 0},
            "up": {"accessible": 1, "colour": 0},
            "right": {"accessible": 1, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs)
    assert action == 1  # Should move DOWN

    # Mock observation: agent is above ghost (row_diff < 0)
    obs_up = {
        "agent_relative_pos": [-2, 0],
        "neighbors": {
            "down": {"accessible": 1, "colour": 0},
            "up": {"accessible": 1, "colour": 0},
            "right": {"accessible": 1, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_up)
    assert action == 3  # Should move UP

    # Mock observation: horizontal priority (abs_col_diff > abs_row_diff)
    # col_diff > 0 -> should try right
    obs_right = {
        "agent_relative_pos": [0, 2],
        "neighbors": {
            "down": {"accessible": 1, "colour": 0},
            "up": {"accessible": 1, "colour": 0},
            "right": {"accessible": 1, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_right)
    assert action == 2  # Should move RIGHT

    # col_diff < 0 -> should try left
    obs_left = {
        "agent_relative_pos": [0, -2],
        "neighbors": {
            "down": {"accessible": 1, "colour": 0},
            "up": {"accessible": 1, "colour": 0},
            "right": {"accessible": 1, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_left)
    assert action == 0  # Should move LEFT

    # Fallbacks when vertical/horizontal preferred move is blocked
    # Row diff positive, but down is blocked -> fall back to horizontal
    obs_fallback_row = {
        "agent_relative_pos": [2, 1],
        "neighbors": {
            "down": {"accessible": 0, "colour": 0},
            "up": {"accessible": 1, "colour": 0},
            "right": {"accessible": 1, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_fallback_row)
    assert action == 2  # right

    # Row diff negative, up is blocked -> fall back to horizontal (left)
    obs_fallback_row_up = {
        "agent_relative_pos": [-2, -1],
        "neighbors": {
            "down": {"accessible": 1, "colour": 0},
            "up": {"accessible": 0, "colour": 0},
            "right": {"accessible": 1, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_fallback_row_up)
    assert action == 0  # left

    # Col diff positive, but right is blocked -> fall back to vertical (down/up)
    obs_fallback_col = {
        "agent_relative_pos": [1, 2],
        "neighbors": {
            "down": {"accessible": 1, "colour": 0},
            "up": {"accessible": 1, "colour": 0},
            "right": {"accessible": 0, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_fallback_col)
    assert action == 1  # down

    obs_fallback_col_up = {
        "agent_relative_pos": [-1, 2],
        "neighbors": {
            "down": {"accessible": 1, "colour": 0},
            "up": {"accessible": 1, "colour": 0},
            "right": {"accessible": 0, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_fallback_col_up)
    assert action == 3  # up

    # Fallback to any accessible direction when all optimal paths are blocked
    obs_any_fallback = {
        "agent_relative_pos": [2, 2],
        "neighbors": {
            "down": {"accessible": 0, "colour": 0},
            "up": {"accessible": 0, "colour": 0},
            "right": {"accessible": 0, "colour": 0},
            "left": {"accessible": 1, "colour": 0},
        },
    }
    action = agent.get_action(obs_any_fallback)
    assert action == 0  # left

    # No directions accessible
    obs_blocked = {
        "agent_relative_pos": [2, 2],
        "neighbors": {
            "down": {"accessible": 0, "colour": 0},
            "up": {"accessible": 0, "colour": 0},
            "right": {"accessible": 0, "colour": 0},
            "left": {"accessible": 0, "colour": 0},
        },
    }
    action = agent.get_action(obs_blocked)
    assert action == 0  # stay in place


def test_random_ghost_agent():
    action_space = gym.spaces.Discrete(4)
    agent = RandomGhostAgent(action_space)
    obs = {}
    action = agent.get_action(obs)
    assert action in [0, 1, 2, 3]


def test_random_player_agent():
    action_space = gym.spaces.Discrete(4)
    agent = RandomPlayerAgent(action_space)
    obs = {}
    action = agent.get_action(obs)
    assert action in [0, 1, 2, 3]
