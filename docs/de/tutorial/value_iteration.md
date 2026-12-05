# Value Iteration Tutorial

Value Iteration ist ein klassischer Dynamic Programming Algorithmus, der verwendet wird, um die optimale Value Function $v^*$ zu finden. In diesem Projekt nutzen wir ihn zur präzisen Pfadplanung.

## Konzept

Bei der Value Iteration berechnen wir iterativ den Wert jedes Zustands (Zelle), basierend auf den Belohnungen der benachbarten Zustände und deren eigenen Werten.

Die Bellman-Gleichung ist das Herzstück:
$$V(s) \leftarrow \max_a \sum_{s', r} p(s', r | s, a) [r + \gamma V(s')]$$

In unserem Grid bedeutet das:  
- **Ziel**: Hoher positiver Wert (100).  
- **Normaler Schritt**: Kleiner negativer Wert (-1).  
- **Hindernisse/Wände**: Verhindern Bewegung (Zustandswert bleibt niedrig).  

### Vereinfachungen in der Implementierung

Die Funktion `TaskPlanner.value_iteration()` in `planner.py` rechnet bewusst mit einem vereinfachten Modell. Das solltest du kennen, wenn du sie mit der allgemeinen Bellman-Gleichung oben vergleichst:  
- **Deterministische Übergänge**: Rutschen wird ignoriert. Jede Aktion führt mit Wahrscheinlichkeit 1 zum Nachbarfeld (oder bei einer Wand zum selben Feld). Die Summe über $s'$ fällt damit weg: $V(s) \leftarrow \max_a \left[-1 + \gamma V(s')\right]$ mit $\gamma = 0.9$.  
- **Zielwert statt Zielbelohnung**: Der Wert des Zielfelds wird fest auf $V(\text{Ziel}) = 100$ gesetzt. In der Lehrbuch-Formulierung bekäme man stattdessen beim Betreten des Ziels die Belohnung +100, und der Endzustand hätte den Wert 0. Die Zahlenwerte unterscheiden sich dadurch, die beste Aktion in jedem Feld ist aber dieselbe. Achtung: In der Lehrbuch-Variante muss man die Aktion über $r + \gamma V(s')$ wählen, also mit Belohnung; hier genügt der größte Wert $V(s')$ des Nachbarfelds.  
- **Kein Geist**: Der Geist kommt im Modell nicht vor.  
- **Nur ein Ziel**: Nur das übergebene Zielfeld ist ein Endzustand. Ein weiteres Zielfeld wie (3,4) „Stopp“ ist für die Value Iteration ein normales Feld, beendet in der echten Umgebung aber die Episode.  

Unter diesen Annahmen führt die gierige Wahl der Aktion mit dem höchsten Nachfolgerwert immer auf einem kürzesten Weg zum Ziel. Bei `slip_probability > 0` ist die Strategie für die echte, stochastische Umgebung allerdings nicht garantiert optimal.

## Interaktives Notebook

Du kannst den Algorithmus Schritt für Schritt in unserem interaktiven Jupyter Notebook nachvollziehen und trainieren:

[![Open In Colab](../../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Value_Iteration.ipynb)

## Implementierung im Projekt

Im Code findest du die Implementierung in:  
- `src/custom_grid_env/planner.py`: Hier liegt die Logik für `value_iteration()`.  
- `src/custom_grid_env/agents/value_iteration_agent.py`: Der Agent, der diese Werte nutzt, um die beste Aktion zu wählen.  
