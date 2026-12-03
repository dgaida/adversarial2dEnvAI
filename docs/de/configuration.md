# Konfiguration

Die `custom_grid_env` kann über verschiedene Parameter angepasst werden, hauptsächlich über das `AgentInterface`.

## AgentInterface Parameter

Beim Initialisieren des `AgentInterface` können folgende Parameter übergeben werden:

| Parameter | Typ | Standard | Beschreibung |
|-----------|------|---------|-------------|
| `render` | bool | `True` | Aktiviert die grafische Anzeige via Pygame. |
| `render_mode` | str | `None` | Der Render-Modus ("human" oder "rgb_array"). Standardmäßig "rgb_array", wenn `render=True`. |
| `step_delay` | int | `100` | Verzögerung in Millisekunden zwischen den Schritten bei der Anzeige. |
| `slip_probability` | float | `0.2` | Wahrscheinlichkeit (0.0 bis 1.0), dass der Agent rutscht. |
| `slip_type` | str | `"longitudinal"` | Art des Rutschens ("longitudinal" oder "perpendicular"). |
| `ghost_agent_class` | Type | `ChaseGhostAgent` | Klasse, die das Verhalten des Geistes steuert. Sie wird als `klasse(action_space, env=env)` erzeugt; eigene Klassen erben daher am besten von `BaseAgent`. |
| `use_particle_filter` | bool | `True` | Ob der Partikelfilter zur Zustandsschätzung verwendet werden soll. |
| `pf_num_particles` | int | `200` | Anzahl der Partikel im Filter. |
| `pf_sensor_mode` | str | `"both"` | Sensormodus für den PF ("color", "cnn" oder "both"). |
| `show_particles` | bool | `True` | Ob Partikel im Renderer angezeigt werden sollen. |
| `color_sensor_quality` | float | `0.8` | Wahrscheinlichkeit, mit der der Farbsensor die richtige Farbe misst (siehe [Lokalisierung](usage/localization.md)). |
| `deterministic` | bool | `False` | Schaltet das Rutschen ab: Der Agent bewegt sich immer wie beabsichtigt. Partikelfilter und `ExpectimaxAgent` rechnen trotzdem mit `slip_probability`; setze diese für ein passendes Modell auf `0.0`. |
| `use_ghost` | bool | `True` | Ob der Geist mitspielt. Bei `False` zieht nur der Agent und kann nicht gefangen werden. |
| `vision_model_path` | str | `None` | Pfad zu einem eigenen CNN-Modell (`.keras`). Standardmäßig wird das mitgelieferte, vortrainierte Modell genutzt. |

## Beispiel Konfiguration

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

## Reproduzierbare Läufe (Seed)

Mit einem Seed in `reset()` läuft ein Experiment jedes Mal gleich ab. Das hilft, Ergebnisse zu vergleichen oder einen Fehler nachzustellen:

```python
interface = AgentInterface(render=False)
obs = interface.reset(seed=42)
```

Der Seed steuert:  

- das Rutschen und den Farbsensor der Umgebung,  
- den Partikelfilter (Startpartikel, Bewegungsmodell, Resampling),  
- `action_space.sample()`, das `RandomPlayerAgent` und `RandomGhostAgent` nutzen.  

Weitere `reset()`-Aufrufe ohne Seed setzen die Zufallsfolgen fort. Ein Training über viele Episoden ist also reproduzierbar, wenn nur der erste `reset()` einen Seed bekommt.

Der `QLearningAgent` hat einen eigenen Zufallsgenerator für die Exploration. Ihn setzt du mit `seed`:

```python
from custom_grid_env.agents.q_learning_agent import QLearningAgent

agent = QLearningAgent(interface.get_action_space(), env=interface.env, seed=42)
```

!!! note
    Umgebung, Partikelfilter und Agenten verwenden nicht den globalen Zufallszustand von NumPy. `np.random.seed()` hat auf sie daher keinen Einfluss; nutze die Seeds oben.
