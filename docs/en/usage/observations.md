# Observations

## Structure

The observation returned by `reset()` and `step()` is a nested dictionary. On the start cell it looks like this:

```python
{
    "current_cell": {"colour": 0, "has_item": array([0, 0, 0]), "is_goal": 0, "text": "Start"},
    "neighbors": {
        "up": {"accessible": 0, "colour": 0},
        "right": {"accessible": 1, "colour": 0},
        "down": {"accessible": 1, "colour": 0},
        "left": {"accessible": 1, "colour": 1},
    },
    "ghost_relative_pos": array([3, 2]),
    "ghost_distance": 5,
}
```

## Details

| Field | Type | Description |
|-------|------|-------------|
| `current_cell["colour"]` | int | Ground color of the cell: 0=white, 1=red, 2=green |
| `current_cell["has_item"]` | array of 3 values (0/1) | Items on the cell in the order `[dog, flower, notes]`. "flower" also covers two flowers, "notes" one or two notes. |
| `current_cell["is_goal"]` | int | 1 if the cell is a goal, else 0 |
| `current_cell["text"]` | str | Label of the cell: `"Start"`, `"Ziel"`, `"Stopp"` or empty |
| `neighbors[direction]["accessible"]` | int | 1 if the neighboring cell can be entered, 0 if a wall or the boundary is in the way. Directions: `"up"`, `"right"`, `"down"`, `"left"` |
| `neighbors[direction]["colour"]` | int | Ground color of the neighboring cell (0 outside the grid) |
| `ghost_relative_pos` | array `[row, col]` | Position of the ghost minus position of the agent. `[1, 0]` means: the ghost is one cell below the agent. |
| `ghost_distance` | int | Length of the shortest path to the ghost in steps, taking walls into account |

!!! note "`colour` and `color`"
    The observation and the grid use the British spelling `colour` (e.g. `obs["current_cell"]["colour"]`, `env.grid[r, c]["colour"]`). The color sensor uses the American spelling `color` (`color_sensor_quality`, `info["color_measurement"]`). Both mean the same; the names are kept for compatibility.

## Info Dictionary

In addition, `interface.step()` returns an `info` dictionary as its fourth value (after `reset()` it is available as `interface.last_info`). It can contain the following entries:

- `current_turn`: Who moves next (`"agent"` or `"ghost"`). As long as the episode continues, this is always `"agent"` after `interface.step()`, because the ghost moves automatically there.  
- `mover`: Who moved last (`"agent"` or `"ghost"`).  
- `ghost_distance`: As in the observation.  
- `intended_action`: The action intended by the agent as text (`"left"`, `"down"`, `"right"` or `"up"`).  
- `actual_action`: The movement actually performed. It differs when slipping, e.g. `"stay"` (did not move), `"down, down"` (two steps) or a sideways direction.  
- `slipped`: `True` if the agent slipped in this step.  
- `color_measurement`: A noisy measurement of the ground color (0=white, 1=red, 2=green). It is correct with probability `color_sensor_quality` (default 0.8).  
- `cnn_prediction`: A tuple `(class_name, probability)` with the CNN's prediction for the current cell (`dog`, `flower`, or `background`). It is computed in **every step**, also on cells without an item, but **only if the particle filter is active** (`use_particle_filter=True`, the default) and a model is loaded.  
- `cnn_probs`: The probabilities of all three classes in the order `[dog, flower, background]` (same conditions as `cnn_prediction`).  
- `estimated_pos`: The particle filter's estimate (only with `use_particle_filter=True`): `cell_pos` is the most likely cell `[row, col]`, `float_pos` the weighted mean of all particles.  
- `particles` and `show_particles`: The particle positions for drawing (only with `render=True` and `show_particles=True`).  
- `reached_goal` and `caught_by_ghost`: `True` if the episode ends because of it. These keys only exist in that case.  
