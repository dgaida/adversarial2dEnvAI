# Gitter-Umgebung

Das CustomGrid ist ein 4x5 Gitter mit speziellen Feldern, Gegenständen und Hindernissen.

## Gitter-Layout

Das Gitter besteht aus 4 Zeilen (0-3) und 5 Spalten (0-4).

## Zellen-Farben

Einige Zellen haben Hintergrundfarben, die der Agent wahrnehmen kann:  
- **Rot**: Wird für bestimmte Muster verwendet.  
- **Grün**: Wird für bestimmte Muster verwendet.  
- **Weiß**: Standardfarbe.  

## Gegenstände

In der Welt sind verschiedene Gegenstände verteilt:  
- **Hund (dog)**: Wird vom CNN-Sensor erkannt, wenn der Agent auf dem Feld steht (siehe [Beobachtungen](observations.md)).  
- **Blume (flower)**: Wird vom CNN-Sensor erkannt, wenn der Agent auf dem Feld steht (siehe [Beobachtungen](observations.md)).  
- **Noten (notes)**: Werden in der Beobachtung (Observation) angezeigt.  

## Start und Ziele

- **Start** (0,2): Startfeld des Agenten.  
- **Ziele**: Im Standard-Gitter gibt es **zwei** Zielfelder, (3,1) „Ziel“ und (3,4) „Stopp“. Betritt der Agent eines davon, endet die Episode mit +100.  
- **Geist**: Er startet auf (3,4), also auf einem Zielfeld. Betritt der Agent ein Feld, auf dem der Geist steht, gilt er als gefangen (−50), auch wenn es ein Zielfeld ist.  
- **Agenten mit Zielwissen**: `MinimaxAgent`, `ExpectimaxAgent` (Distanz-Heuristik) und `ValueIterationAgent` steuern das **erste** Zielfeld in zeilenweiser Reihenfolge an, also (3,1). In der Suche zählt das Erreichen jedes Zielfelds trotzdem als Endzustand.  
- **Ziel ändern**: `env.set_goal((zeile, spalte))` macht genau dieses Feld zum einzigen Ziel.  

## Wände

Wände blockieren die Bewegung zwischen Zellen in beide Richtungen.  
- **Horizontale Wände** blockieren Auf/Ab-Bewegungen. `env.walls_horizontal[r, c] = True` bedeutet: Wand **unterhalb** von Feld (r, c), also zwischen (r, c) und (r+1, c).  
- **Vertikale Wände** blockieren Links/Rechts-Bewegungen. `env.walls_vertical[r, c] = True` bedeutet: Wand **rechts** von Feld (r, c), also zwischen (r, c) und (r, c+1).  
- Der Rand des Gitters wirkt immer wie eine Wand.  

### Wände ändern

Die Wände sind zwei boolesche NumPy-Arrays der Form `(4, 5)`. Sie können sie nach dem Erzeugen der Umgebung direkt ändern. `reset()` setzt sie nicht zurück:

```python
from custom_grid_env.interface import AgentInterface

interface = AgentInterface(render=False)
env = interface.env

env.walls_horizontal[2, 0] = True   # Wand zwischen (2,0) und (3,0)
env.walls_vertical[1, 2] = False    # Wand zwischen (1,2) und (1,3) entfernen

obs = interface.reset()
```

Bewegung, Partikelfilter, Abstandsberechnung und Darstellung lesen die Wände bei jedem Aufruf neu aus und berücksichtigen Änderungen sofort. Ein `ValueIterationAgent` berechnet seine Werte dagegen nur neu, wenn sich das Ziel ändert: Erzeugen Sie ihn nach einer Wandänderung neu.

## Aufgabenplanung (Task Planning)

Die Umgebung ist eng mit dem `TaskPlanner` verzahnt, um komplexe Missionen zu ermöglichen. Der `TaskPlanner` nutzt:  
- **Grid-Beschreibungen**: Automatisch generierte Texte über den Zustand der Welt.  
- **LLM-Integration**: Extraktion von Zielen aus natürlicher Sprache.  
- **Optimierung**: TSP-Solver für effiziente Routen und Value Iteration für die Pfadfindung.  

Weitere Details finden Sie im [Task Planning Tutorial](../tutorial/task_planning.md).
