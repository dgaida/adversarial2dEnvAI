# Configuration

The `custom_grid_env` can be customized via various parameters, primarily through the `AgentInterface`.

## AgentInterface Parameters

When initializing the `AgentInterface`, the following parameters can be passed:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `render` | bool | `True` | Enables graphical display via Pygame. |
| `render_mode` | str | `None` | The mode to render with ("human" or "rgb_array"). Defaults to "rgb_array" if `render=True`. |
| `step_delay` | int | `100` | Delay in milliseconds between steps when rendering. |
| `slip_probability` | float | `0.2` | Probability (0.0 to 1.0) of the agent slipping. |
| `slip_type` | str | `"longitudinal"` | Type of slipping ("longitudinal" or "perpendicular"). |
| `ghost_agent_class` | Type | `ChaseGhostAgent` | Class that controls the ghost's behavior. It is created as `cls(action_space, env=env)`, so custom classes should inherit from `BaseAgent`. |
| `use_particle_filter` | bool | `True` | Whether to use the particle filter for state estimation. |
| `pf_num_particles` | int | `200` | Number of particles in the filter. |
| `pf_sensor_mode` | str | `"both"` | Sensor mode for the PF ("color", "cnn", or "both"). |
| `show_particles` | bool | `True` | Whether to show particles in the renderer. |
| `color_sensor_quality` | float | `0.8` | Probability that the color sensor measures the correct color (see [Localization](usage/localization.md)). |
| `deterministic` | bool | `False` | Turns slipping off: the agent always moves as intended. The particle filter and `ExpectimaxAgent` still use `slip_probability`; set it to `0.0` for a matching model. |
| `use_ghost` | bool | `True` | Whether the ghost takes part. With `False`, only the agent moves and cannot be caught. |
| `vision_model_path` | str | `None` | Path to an own CNN model (`.keras`). By default, the pre-trained model shipped with the package is used. |

## Example Configuration

```python
from custom_grid_env.interface import AgentInterface
from custom_grid_env.agents.random_ghost_agent import RandomGhostAgent

interface = AgentInterface(
    render=True,
    slip_probability=0.1,
    slip_type="perpendicular",
    ghost_agent_class=RandomGhostAgent,
    pf_num_particles=500
)
```

## Reproducible Runs (Seed)

With a seed in `reset()`, an experiment runs the same way every time. This helps to compare results or to reproduce a bug:

```python
interface = AgentInterface(render=False)
obs = interface.reset(seed=42)
```

The seed controls:  

- slipping and the color sensor of the environment,  
- the particle filter (initial particles, motion model, resampling),  
- `action_space.sample()`, which `RandomPlayerAgent` and `RandomGhostAgent` use.  

Later `reset()` calls without a seed continue the random sequences. Training over many episodes is therefore reproducible if only the first `reset()` gets a seed.

The `QLearningAgent` has its own random generator for exploration. You set it with `seed`:

```python
from custom_grid_env.agents.q_learning_agent import QLearningAgent

agent = QLearningAgent(interface.get_action_space(), env=interface.env, seed=42)
```

!!! note
    The environment, the particle filter and the agents do not use NumPy's global random state. `np.random.seed()` therefore has no effect on them; use the seeds above.
