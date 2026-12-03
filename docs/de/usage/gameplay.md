# Spielmechanik

## Turn System

Das Spiel verwendet ein **abwechselndes Rundensystem**:

1. **Agentenzug**: Der Agent wählt eine Aktion aus und führt sie aus.  
2. **Geisterzug**: Der Geist bewegt sich automatisch gemäß seiner konfigurierten Strategie.  

Jeder Aufruf von `interface.step(action)` verarbeitet beide Züge und gibt den resultierenden Zustand zurück.

## Agenten-Verhalten

Sie können verschiedene Agenten-Typen verwenden, um das Gitter zu navigieren:

- **RandomPlayerAgent**: Wählt in jedem Zug zufällig eine der vier möglichen Aktionen aus.  
- **MinimaxAgent**: Nutzt den Minimax-Algorithmus mit Alpha-Beta-Pruning, um optimale Züge unter Berücksichtigung des Geistes zu finden.  
- **ExpectimaxAgent**: Ähnlich wie Minimax, berücksichtigt aber die Stochastik der Umgebung (Rutschen).  

## Geister-Verhalten

Das Verhalten des Gespensts kann über den `AgentInterface` oder die GUI angepasst werden. Folgende Implementierungen stehen zur Verfügung:

- **ChaseGhostAgent (Standard)**: Der Geist geht *gierig* (greedy) auf den Agenten zu: Er bevorzugt die Achse (Zeile oder Spalte) mit dem größeren Abstand und weicht auf die andere Achse aus, wenn eine Wand im Weg ist. Er plant keinen Pfad und kann deshalb hinter Wänden hängen bleiben. Steht der Agent z. B. auf (0,0), pendelt ein Geist auf (0,1) zwischen (0,1) und (0,2) hin und her.  
- **RandomGhostAgent**: Der Geist wählt in jedem Zug zufällig eine der vier möglichen Aktionen aus.  
- **MinimaxAgent (als Geist)**: Der Geist kann ebenfalls Minimax verwenden, um den Agenten aktiv in die Enge zu treiben.  

## Aktionen

Sowohl der Agent als auch der Geist nutzen denselben Aktionsraum:

| Aktion | Konstante      | Richtung | Effekt     |
|--------|----------------|----------|------------|
| 0      | `Action.LEFT`  | Links    | Spalte - 1 |
| 1      | `Action.DOWN`  | Runter   | Zeile + 1  |
| 2      | `Action.RIGHT` | Rechts   | Spalte + 1 |
| 3      | `Action.UP`    | Hoch     | Zeile - 1  |

`Action` ist ein `IntEnum`, also eine Zahl mit Namen. Du kannst die Konstanten oder die Zahlen verwenden, beides ist gleichwertig:

```python
from custom_grid_env import Action, AgentInterface

interface = AgentInterface(render=False)
obs = interface.reset()
obs, reward, done, info = interface.step(Action.RIGHT)  # wie interface.step(2)
```

Eine ungültige Aktion (z. B. `4`) löst einen `ValueError` aus.

## Gitter-Grenzen

Die Umgebung ist **nicht-zyklisch**. Das bedeutet, dass es keinen "Wrap-around"-Effekt gibt; wenn sich ein Agent oder Geist am Rand des Gitters befindet und sich in Richtung der Grenze bewegt, bleibt er in seinem aktuellen Feld. Die Grenzen des Gitters wirken effektiv wie permanente Wände.

## Rutschwahrscheinlichkeit (Slip)

Die Umgebung enthält eine stochastische Rutschmechanik für den Agenten. Bei einer konfigurierten Wahrscheinlichkeit $P_{\text{slip}}$ bewegt sich der Agent anders als beabsichtigt:

- **Senkrechtes Rutschen (Perpendicular Slipping)**: Der Agent bewegt sich in eine senkrechte Richtung (gleichmäßig auf die beiden senkrechten Richtungen verteilt).  
- **Längsrutschen (Longitudinal Slipping)**: Der Agent bewegt sich in die gleiche Richtung, bleibt aber entweder stehen oder bewegt sich doppelt so weit.  

### Visualisierung der Rutschwahrscheinlichkeiten

#### 1. Senkrechtes Rutschen (Perpendicular)
In diesem Modell besteht bei einem Slip die Gefahr, dass der Agent nach links oder rechts (relativ zur Gehrichtung) abweicht.

```mermaid
graph TD
    Start((Start)) -- "1 - P_slip" --> Target[Beabsichtigtes Feld]
    Start -- "P_slip / 2" --> Left[Linkes Feld]
    Start -- "P_slip / 2" --> Right[Rechtes Feld]
```

#### 2. Längsrutschen (Longitudinal)
In diesem Modell (Standard) bleibt der Agent bei einem Slip entweder stehen oder "rutscht" ein Feld weiter als geplant.

```mermaid
graph TD
    Start((Start)) -- "1 - P_slip" --> Target[Beabsichtigtes Feld]
    Start -- "P_slip / 2" --> Stay[Aktuelles Feld / Stehen bleiben]
    Start -- "P_slip / 2" --> Double[Zwei Felder vorwärts]
```
