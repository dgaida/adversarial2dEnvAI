# Gameplay Mechanics

## Turn System

The game uses an **alternating turn system**:

1. **Agent's Turn**: The agent selects an action and executes it.  
2. **Ghost's Turn**: The ghost moves automatically according to its configured strategy.  

Each call to `interface.step(action)` processes both turns and returns the resulting state.

## Agent Behaviors

You can use different types of agents to navigate the grid:

- **RandomPlayerAgent**: Randomly selects one of the four possible actions in each turn.  
- **MinimaxAgent**: Uses the Minimax algorithm with Alpha-Beta pruning to find optimal moves while considering the ghost.  
- **ExpectimaxAgent**: Similar to Minimax, but accounts for the stochasticity of the environment (slipping).  

## Ghost Behaviors

The behavior of the ghost can be adjusted via the `AgentInterface` or the GUI. The following implementations are available:

- **ChaseGhostAgent (Default)**: The ghost moves *greedily* toward the agent: it prefers the axis (row or column) with the larger distance and falls back to the other axis if a wall is in the way. It does not plan a path and can therefore get stuck behind walls. For example, if the agent stands on (0,0), a ghost on (0,1) oscillates between (0,1) and (0,2).  
- **RandomGhostAgent**: The ghost randomly selects one of the four possible actions in each turn.  
- **MinimaxAgent (as Ghost)**: The ghost can also use Minimax to actively corner the agent.  

## Actions

Both the agent and the ghost use the same action space:

| Action | Constant       | Direction | Effect     |
|--------|----------------|-----------|------------|
| 0      | `Action.LEFT`  | Left      | Column - 1 |
| 1      | `Action.DOWN`  | Down      | Row + 1    |
| 2      | `Action.RIGHT` | Right     | Column + 1 |
| 3      | `Action.UP`    | Up        | Row - 1    |

`Action` is an `IntEnum`, i.e. a number with a name. You can use the constants or the numbers, both are equivalent:

```python
from custom_grid_env import Action, AgentInterface

interface = AgentInterface(render=False)
obs = interface.reset()
obs, reward, done, info = interface.step(Action.RIGHT)  # same as interface.step(2)
```

An invalid action (e.g. `4`) raises a `ValueError`.

## Grid Boundaries

The environment is **non-cycling**. This means there is no "wrap-around" effect; if an agent or ghost is at the edge of the grid and moves towards the boundary, it will remain in its current cell. The boundaries of the grid effectively act as permanent walls.

## Slip Probability

The environment includes a stochastic slip mechanic for the agent. With a configured probability $P_{\text{slip}}$, the agent moves differently than intended:

- **Perpendicular Slipping**: The agent moves in a perpendicular direction (equally distributed between the two perpendicular directions).  
- **Longitudinal Slipping**: The agent moves in the same direction but either stays in place or moves twice as far.  

### Visualizing Slip Probabilities

#### 1. Perpendicular Slipping
In this model, if a slip occurs, there is a risk that the agent deviates to the left or right (relative to the direction of movement).

```mermaid
graph TD
    Start((Start)) -- "1 - P_slip" --> Target[Intended Cell]
    Start -- "P_slip / 2" --> Left[Left Cell]
    Start -- "P_slip / 2" --> Right[Right Cell]
```

#### 2. Longitudinal Slipping
In this model (default), if a slip occurs, the agent either stays in place or "slips" one cell further than planned.

```mermaid
graph TD
    Start((Start)) -- "1 - P_slip" --> Target[Intended Cell]
    Start -- "P_slip / 2" --> Stay[Current Cell / Stay in Place]
    Start -- "P_slip / 2" --> Double[Two Cells Forward]
```
