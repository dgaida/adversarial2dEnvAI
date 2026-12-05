# Tutorial: Particle Filter and Sensor Fusion

This tutorial explains how the particle filter is used in the `CustomGrid` environment for agent localization. It is aimed at computer science students at the bachelor level.

## The Problem: Where am I?

In a realistic robotics application, the robot often does not know its exact position. It knows which action it has performed (e.g., "take one step forward"), but due to uncertainties (slipping on the floor), the result is stochastic.

The **particle filter** is an algorithm that uses a set of hypotheses (particles) to represent the likely position of the agent.

## How the Particle Filter Works

A particle filter works in a cycle of three steps:

1.  **Prediction**: Each particle is moved according to the agent's action. The motion model (including slip probability) is simulated.  
2.  **Correction (Update)**: Based on the sensor measurements, each particle is evaluated. Particles whose position matches the measurements well receive a higher weight.  
3.  **Resampling**: Particles with low weight are removed, while particles with high weight are multiplied. This way, the "cloud" concentrates on the most likely locations.  

## Sensor Fusion in CustomGrid

The particle filter in this environment combines two different sensor types (**sensor fusion**) to estimate the position:

### 1. The Color Sensor
The agent has a sensor that measures the ground color (white, red, green). This sensor has an accuracy of **80%**.  
- If a particle is on a red cell and the sensor reports "red", the probability for this particle increases.  
- If the sensor reports "green" even though the particle is on a red cell, the probability decreases.  

### 2. The CNN (Visual Recognition)
The trained Convolutional Neural Network provides probabilities for the classes `dog`, `flower`, and `background`.
The particle filter uses these predictions as measurements:  
- Each particle "looks" at the map: Which object is at my (hypothetical) position?  
- The likelihood of a particle is calculated from the probability that the CNN outputted for exactly this object.  

## Mathematical Combination

We assume that the sensors are conditionally independent. The total probability $P$ for a particle results from the product of the individual probabilities:

$$p(z_{\text{color}}, z_{\text{cnn}} | s) = p(z_{\text{color}} | s) \cdot p(z_{\text{cnn}} | s)$$

Through this combination, the agent can determine its position even if a single sensor is very noisy. For example, if the CNN is uncertain, the color sensor can often help to narrow down the position on the grid.

## Reading the Probability Distribution

Next to the grid, the Colab GUIs show where the particle filter believes the agent is, as a contour plot:

![Particle filter distribution at the start, after 3 and after 9 steps](../../assets/pf_belief_contour.png)

- **Colour**: The darker, the more likely the agent is there. Each cell carries a hill whose peak is the probability of that cell (sum of the particle weights). The scale is fixed from 0 to 1, so an uncertain distribution stays pale.  
- **Green circle**: the true position of the agent. The particle filter does not know it; it is only shown for comparison.  
- **Red X**: the estimated position, i.e. the cell with the highest probability. It is the same position as "Est. Pos" in the info panel below the grid, and it is exactly the cell the agent uses with *Agent Knowledge: estimated*.  
- **Black lines**: the walls.  

In the example, the distribution at the start (*Step 0*) is still spread over the whole grid, and the X is practically random. After three steps, three hypotheses remain, after nine steps essentially two: the agent is either at (1, 2) or at (3, 4), because both cells look the same to the sensors. The filter considers (3, 4) more likely and is wrong. An agent with *Agent Knowledge: estimated* would now plan from the wrong cell until new measurements separate the hypotheses. The GUI deliberately does not use the weighted mean of the particles (`float_pos`): here it would lie between the two hills, at a place where the agent cannot be.

You can also draw the plot in your own notebooks:

```python
import matplotlib.pyplot as plt
import numpy as np
from custom_grid_env.interface import AgentInterface
from custom_grid_env.plotting import plot_position_distribution

interface = AgentInterface(render=False, use_particle_filter=True)
interface.reset(seed=3)
interface.step(1)  # action "down"

env, pf = interface.env, interface.pf
fig, ax = plt.subplots()
plot_position_distribution(
    ax,
    np.array(pf.get_particles()),
    pf.weights,
    env.rows,
    env.cols,
    walls_horizontal=env.walls_horizontal,
    walls_vertical=env.walls_vertical,
    estimated_pos=pf.get_estimated_position()["cell_pos"],
    true_pos=env.agent_pos,
)
plt.show()
```

## Exercise for Students

1.  **Influence of Sensors**: Test the particle filter in the `Colab_GUI_Demo` with only the color sensor, only the CNN, and with both. Observe how quickly the particle cloud converges.  
2.  **Slip Models**: Compare "perpendicular" slipping with "longitudinal" slipping. Which model makes localization more difficult?  
3.  **Number of Particles**: Reduce the number of particles in the `AgentInterface`. At what number does the estimate become unstable?  

### Specialized Particle Filter Demo
For a simplified demo focusing exclusively on the particle filter (no ghost, manual goal selection), use this notebook:
[![Open In Colab](../../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Particle_Filter_Demo.ipynb)
