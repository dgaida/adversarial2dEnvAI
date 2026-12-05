# Value Iteration Tutorial

Value Iteration is a classic dynamic programming algorithm used to find the optimal value function $v^*$. In this project, we use it for precise path planning.

## Concept

In Value Iteration, we iteratively calculate the value of each state (cell) based on the rewards of neighboring states and their own values.

The Bellman equation is at its core:
$$V(s) \leftarrow \max_a \sum_{s', r} p(s', r | s, a) [r + \gamma V(s')]$$

In our grid, this means:  
- **Goal**: High positive value (100).  
- **Normal Step**: Small negative value (-1).  
- **Obstacles/Walls**: Prevent movement (state value remains low).  

### Simplifications in the Implementation

The function `TaskPlanner.value_iteration()` in `planner.py` deliberately uses a simplified model. Keep this in mind when comparing it with the general Bellman equation above:  
- **Deterministic transitions**: Slipping is ignored. Every action leads to the neighboring cell with probability 1 (or to the same cell if there is a wall). The sum over $s'$ therefore disappears: $V(s) \leftarrow \max_a \left[-1 + \gamma V(s')\right]$ with $\gamma = 0.9$.  
- **Goal value instead of goal reward**: The goal's value is fixed to $V(\text{goal}) = 100$. In the textbook formulation, entering the goal would instead yield a reward of +100 and the terminal state would have value 0. The numbers differ, but the best action in every cell is the same. Note: in the textbook variant, the action must be chosen by $r + \gamma V(s')$, i.e. including the reward; here, the largest neighbor value $V(s')$ is sufficient.  
- **No ghost**: The ghost is not part of the model.  
- **Single goal**: Only the given goal cell is terminal. Another goal cell such as (3,4) "Stopp" is an ordinary cell for value iteration, but ends the episode in the real environment.  

Under these assumptions, greedily choosing the action with the highest successor value always follows a shortest path to the goal. With `slip_probability > 0`, however, the policy is not guaranteed to be optimal for the real, stochastic environment.

## Interactive Notebook

You can follow and train the algorithm step-by-step in our interactive Jupyter notebook:

[![Open In Colab](../../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Value_Iteration.ipynb)

## Implementation in the Project

In the code, you can find the implementation in:  
- `src/custom_grid_env/planner.py`: Contains the logic for `value_iteration()`.  
- `src/custom_grid_env/agents/value_iteration_agent.py`: The agent that uses these values to select the best action.  
