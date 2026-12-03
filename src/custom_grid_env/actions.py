"""Movement actions shared by the environment, the agents and the particle filter."""

from enum import IntEnum
from typing import Dict, Tuple


class Action(IntEnum):
    """The four movement actions of the agent and the ghost.

    ``Action`` is an ``int``: ``env.step(Action.RIGHT)`` and ``env.step(2)`` do the
    same, so code that uses plain numbers keeps working.

    Example:
        >>> from custom_grid_env import Action
        >>> Action.RIGHT == 2
        True
        >>> Action(3).name
        'UP'
    """

    LEFT = 0
    DOWN = 1
    RIGHT = 2
    UP = 3


#: Change of (row, column) for each action. Row 0 is the top row, so DOWN
#: increases the row index.
ACTION_DELTAS: Dict[Action, Tuple[int, int]] = {
    Action.LEFT: (0, -1),
    Action.DOWN: (1, 0),
    Action.RIGHT: (0, 1),
    Action.UP: (-1, 0),
}

#: The two directions an action can slip to with ``slip_type="perpendicular"``.
PERPENDICULAR: Dict[Action, Tuple[Action, Action]] = {
    Action.LEFT: (Action.DOWN, Action.UP),
    Action.DOWN: (Action.LEFT, Action.RIGHT),
    Action.RIGHT: (Action.DOWN, Action.UP),
    Action.UP: (Action.LEFT, Action.RIGHT),
}
