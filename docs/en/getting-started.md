# Getting Started

Welcome to `custom_grid_env`! This page will help you get familiar with the environment quickly.

## Concepts

The environment simulates a grid where an agent must navigate. The following components play a central role:

1.  **AgentInterface**: The primary interface for your AI agents. It encapsulates the environment, the ghost, and the particle filter.  
2.  **Particle Filter**: A mechanism for estimating the agent's position if it is not exactly known (localization).  
3.  **CNN Classification**: A neural network that processes images of grid cells to recognize objects like dogs or flowers.  

## A Simple Example

Here is a minimal script to start an agent with random movements:

```python
from custom_grid_env.interface import AgentInterface
from custom_grid_env.agents.random_player_agent import RandomPlayerAgent

# Initialize interface
interface = AgentInterface(render=True)
obs = interface.reset()

# Create agent
agent = RandomPlayerAgent(interface.get_action_space())

# Run episode
for _ in range(100):
    action = agent.get_action(obs)
    obs, reward, done, info = interface.step(action)
    if done:
        break

interface.close()
```

## Recommended Learning Path

The topics build on each other. If you are new, work through them in this order: read the page in the docs first, then try the notebook.

| # | Topic | Docs | Notebook |
| :--- | :--- | :--- | :--- |
| 1 | Get to know the environment | [Environment](usage/environment.md), [Gameplay](usage/gameplay.md), [Observations](usage/observations.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Environment_Demo.ipynb) |
| 2 | Value Iteration: planning when the model is known | [Tutorial](tutorial/value_iteration.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Value_Iteration.ipynb) |
| 3 | Q-Learning: learning from experience | [Tutorial](tutorial/q_learning.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Q_Learning.ipynb) |
| 4 | Adversarial search: Minimax and Expectimax against the ghost | [Tutorial](tutorial/adversarial_search.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Adversarial_Search_Demo.ipynb) |
| 5 | CNN: recognizing items on the cells | [Tutorial](tutorial/cnn.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/CNN_Training.ipynb) |
| 6 | Particle filter: estimating the agent's position | [Tutorial](tutorial/particle_filter.md), [Localization](usage/localization.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Particle_Filter_Demo.ipynb) |
| 7 | Task planning: tasks in natural language | [Tutorial](tutorial/task_planning.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Colab_GUI_Demo.ipynb) |

The notebook from step 7 (interactive GUI) combines all topics in one dashboard. It is good for trying things out at any time; only task planning needs a [KI Connect API key](tutorial/task_planning.md#setting-up-the-api-key).
