# Adversarial Search: Minimax & Expectimax

This tutorial explains the implementation and use of Minimax and Expectimax algorithms in the CustomGrid environment.

## Minimax Algorithm

The Minimax algorithm is used in zero-sum games to find the maximum gain (or minimum loss) for a player, assuming that the opponent also plays optimally.

### Alpha-Beta Pruning
To make the search more efficient, our implementation uses Alpha-Beta pruning. This allows ignoring branches in the search tree that cannot affect the final result.

### Usage in CustomGrid
The `MinimaxAgent` evaluates states based on a heuristic that minimizes the distance to the goal and maximizes the distance to the ghost.

```python
from custom_grid_env.agents.adversarial_agents import MinimaxAgent

# Initialize the agent with a search depth of 4
agent = MinimaxAgent(interface.get_action_space(), env=interface.env, depth_limit=4)
```

## Expectimax Algorithm

In stochastic environments (like CustomGrid with slip probability), Minimax is often too pessimistic. Expectimax replaces the min nodes (or opponent nodes) with expectation nodes.

### Probabilities
Expectimax calculates the weighted average of the values of all possible successor states based on the slip probability.

In our implementation, the expectation nodes model two sources of randomness:  
- **Agent slipping**: The possible outcomes of an action are weighted using the environment's `slip_probability` and `slip_type`.  
- **Ghost move**: The ghost is assumed to act **uniformly at random**; each of its four actions has probability 1/4.  

The default ghost (`ChaseGhostAgent`), however, deliberately moves toward the agent. Expectimax therefore plans against a weaker opponent than it actually faces.

```python
from custom_grid_env.agents.adversarial_agents import ExpectimaxAgent

# Initialize the Expectimax agent
agent = ExpectimaxAgent(interface.get_action_space(), env=interface.env, depth_limit=3)
```

## Environmental Assumptions

### Non-cycling Environment
The environment is assumed to be **non-cycling**. This means there are no wrap-around movements. Both Minimax and Expectimax agents explicitly account for this by utilizing the environment's `_move_entity` logic during state simulation.

### Consequences for Strategy
The non-cycling nature of the grid has several strategic implications for adversarial search:

- **Cornering**: Since the grid has fixed boundaries, the ghost (if using Minimax) can effectively trap the agent in a corner or against a wall. The agent, in turn, must avoid being pinned where its movement options are limited.  
- **Boundary Collisions**: When simulating future moves, the agents recognize that actions leading "out of bounds" will result in the entity remaining in its current cell. This is crucial for accurate value estimation in both algorithms.  
- **Simplified Distance**: Heuristics like Manhattan distance or BFS-based shortest path are more straightforward as they don't need to account for modular arithmetic or wrap-around paths.  

## Comparison

| Algorithm | Best Application | Considers Stochasticity |
|-----------|------------------|-------------------------|
| **Minimax** | Deterministic, optimal opponent | No (assumes worst-case) |
| **Expectimax** | Stochastic, average opponent | Yes |

## Heuristic Function

Both agents use an internal heuristic function:  
- **Goal reached**: +10,000  
- **Caught by ghost**: -10,000  
- **Distance to goal**: Penalizes large distances.  
- **Distance to ghost**: Rewards safety buffers.  

### Interactive Demo

Use the `Colab_GUI_Demo` notebook to compare the agents live:
[![Open In Colab](../../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Colab_GUI_Demo.ipynb)

Explore the impact of localization uncertainty on adversarial search with the specialized notebook:
[![Open In Colab](../../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Adversarial_Search_Demo.ipynb)

### Exercises for Students:  
1. **Comparison**: Set the search depth to 3 and compare the survival rates of Minimax and Expectimax against a `ChaseGhostAgent`.  
2. **Ghost Behavior**: Change the ghost's behavior to `Minimax`. Which agent (Minimax vs. Expectimax) performs better now?  
3. **Visibility**: Enable "Estimated State" in the GUI. How does the uncertainty of localization (Particle Filter) affect the quality of the adversarial agents' moves?  
