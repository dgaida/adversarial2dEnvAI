# Grid Environment

The CustomGrid is a 4x5 grid with special fields, items, and obstacles.

## Grid Layout

The grid consists of 4 rows (0-3) and 5 columns (0-4).

## Cell Colours

Some cells have background colours that the agent can perceive:  
- **Red**: Used for certain patterns.  
- **Green**: Used for certain patterns.  
- **White**: Default colour.  

## Items

Various items are distributed throughout the world:  
- **Dog**: Recognised by the CNN sensor while the agent is on the cell (see [Observations](observations.md)).  
- **Flower**: Recognised by the CNN sensor while the agent is on the cell (see [Observations](observations.md)).  
- **Notes**: Displayed in the observations.  

## Start and Goals

- **Start** (0,2): The agent's starting cell.  
- **Goals**: The default grid has **two** goal cells, (3,1) "Ziel" and (3,4) "Stopp". If the agent enters either of them, the episode ends with +100.  
- **Ghost**: It starts on (3,4), i.e. on a goal cell. If the agent enters the cell the ghost is on, it is caught (−50), even on a goal cell.  
- **Agents that use the goal**: `MinimaxAgent`, `ExpectimaxAgent` (distance heuristic) and `ValueIterationAgent` head for the **first** goal cell in row-major order, i.e. (3,1). In the search, reaching any goal cell still counts as a terminal state.  
- **Changing the goal**: `env.set_goal((row, col))` makes exactly this cell the only goal.  

## Walls

Walls block movement between cells in both directions.  
- **Horizontal walls** block up/down movements. `env.walls_horizontal[r, c] = True` means: wall **below** cell (r, c), i.e. between (r, c) and (r+1, c).  
- **Vertical walls** block left/right movements. `env.walls_vertical[r, c] = True` means: wall **to the right of** cell (r, c), i.e. between (r, c) and (r, c+1).  
- The border of the grid always acts as a wall.  

### Changing walls

The walls are two boolean NumPy arrays of shape `(4, 5)`. You can change them directly after creating the environment; `reset()` does not restore them:

```python
from custom_grid_env.interface import AgentInterface

interface = AgentInterface(render=False)
env = interface.env

env.walls_horizontal[2, 0] = True   # wall between (2,0) and (3,0)
env.walls_vertical[1, 2] = False    # remove the wall between (1,2) and (1,3)

obs = interface.reset()
```

Movement, particle filter, distance calculation and rendering read the walls on every call, so changes take effect immediately. A `ValueIterationAgent`, however, only recomputes its values when the goal changes: create a new one after changing walls.

## Task Planning

The environment is tightly integrated with the `TaskPlanner` to enable complex missions. The `TaskPlanner` utilizes:  
- **Grid Descriptions**: Automatically generated texts about the world state.  
- **LLM Integration**: Extraction of targets from natural language.  
- **Optimization**: TSP solver for efficient routes and Value Iteration for pathfinding.  

For more details, see the [Task Planning Tutorial](../tutorial/task_planning.md).
