"""Ghost agent that chases the player."""

from ..actions import Action
from .base_agent import BaseAgent


class ChaseGhostAgent(BaseAgent):
    """Ghost agent that greedily moves toward the player.

    The ghost prefers the axis (row or column) with the larger distance to the
    player and falls back to the other axis if a wall blocks the way. It does not
    plan a path, so it can get stuck behind walls (e.g. oscillating between
    (0, 1) and (0, 2) while the player stands on (0, 0)). This replicates the
    original built-in ghost behavior.
    """

    def get_action(self, observation: dict) -> Action:
        """Choose action to move toward the agent.

        Args:
            observation (dict): Ghost's observation with 'agent_relative_pos'.

        Returns:
            Action: The chosen action.
        """
        agent_relative = observation["agent_relative_pos"]
        row_diff = agent_relative[0]  # Positive = agent is below ghost
        col_diff = agent_relative[1]  # Positive = agent is to the right of ghost

        neighbors = observation["neighbors"]

        # Prioritize direction with larger distance
        if abs(row_diff) >= abs(col_diff):
            # Try vertical first
            if row_diff > 0 and neighbors["down"]["accessible"]:
                return Action.DOWN
            elif row_diff < 0 and neighbors["up"]["accessible"]:
                return Action.UP
            # Fall back to horizontal
            if col_diff > 0 and neighbors["right"]["accessible"]:
                return Action.RIGHT
            elif col_diff < 0 and neighbors["left"]["accessible"]:
                return Action.LEFT
        else:
            # Try horizontal first
            if col_diff > 0 and neighbors["right"]["accessible"]:
                return Action.RIGHT
            elif col_diff < 0 and neighbors["left"]["accessible"]:
                return Action.LEFT
            # Fall back to vertical
            if row_diff > 0 and neighbors["down"]["accessible"]:
                return Action.DOWN
            elif row_diff < 0 and neighbors["up"]["accessible"]:
                return Action.UP

        # If no good move, try any accessible direction
        for action in (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT):
            if neighbors[action.name.lower()]["accessible"]:
                return action

        # Every direction is blocked, so any action keeps the ghost in place.
        return Action.LEFT
