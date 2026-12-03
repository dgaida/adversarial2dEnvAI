# Beobachtungen (Observations)

## Struktur

Die Beobachtung, die `reset()` und `step()` zurückgeben, ist ein verschachteltes Dictionary. So sieht sie auf dem Startfeld aus:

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

| Feld | Typ | Beschreibung |
|-------|------|-------------|
| `current_cell["colour"]` | int | Bodenfarbe des Feldes: 0=weiß, 1=rot, 2=grün |
| `current_cell["has_item"]` | Array aus 3 Werten (0/1) | Gegenstände auf dem Feld in der Reihenfolge `[Hund, Blume, Noten]`. „Blume“ gilt auch für zwei Blumen, „Noten“ für eine oder zwei Noten. |
| `current_cell["is_goal"]` | int | 1, wenn das Feld ein Ziel ist, sonst 0 |
| `current_cell["text"]` | str | Beschriftung des Feldes: `"Start"`, `"Ziel"`, `"Stopp"` oder leer |
| `neighbors[richtung]["accessible"]` | int | 1, wenn das Nachbarfeld begehbar ist, 0, wenn eine Wand oder der Rand im Weg ist. Richtungen: `"up"`, `"right"`, `"down"`, `"left"` |
| `neighbors[richtung]["colour"]` | int | Bodenfarbe des Nachbarfeldes (0 außerhalb des Gitters) |
| `ghost_relative_pos` | Array `[zeile, spalte]` | Position des Geistes minus Position des Agenten. `[1, 0]` heißt: Der Geist steht ein Feld unter dem Agenten. |
| `ghost_distance` | int | Länge des kürzesten Weges zum Geist in Schritten, Wände eingerechnet |

!!! note "`colour` und `color`"
    Beobachtung und Gitter verwenden die britische Schreibweise `colour` (z. B. `obs["current_cell"]["colour"]`, `env.grid[r, c]["colour"]`). Der Farbsensor verwendet die amerikanische Schreibweise `color` (`color_sensor_quality`, `info["color_measurement"]`). Gemeint ist jeweils dasselbe; die Namen bleiben aus Kompatibilitätsgründen unverändert.

## Info Dictionary

Zusätzlich gibt `interface.step()` als vierten Wert ein `info`-Dictionary zurück (nach `reset()` steht es in `interface.last_info`). Es kann folgende Einträge enthalten:

- `current_turn`: Wer als Nächstes zieht (`"agent"` oder `"ghost"`). Solange die Episode weiterläuft, ist das nach `interface.step()` immer `"agent"`, weil der Geist dort automatisch zieht.  
- `mover`: Wer zuletzt gezogen hat (`"agent"` oder `"ghost"`).  
- `ghost_distance`: Wie in der Beobachtung.  
- `intended_action`: Die vom Agenten beabsichtigte Aktion als Text (`"left"`, `"down"`, `"right"` oder `"up"`).  
- `actual_action`: Die tatsächlich ausgeführte Bewegung. Beim Rutschen weicht sie ab, z. B. `"stay"` (stehen geblieben), `"down, down"` (zwei Schritte) oder eine seitliche Richtung.  
- `slipped`: `True`, wenn der Agent in diesem Schritt gerutscht ist.  
- `color_measurement`: Eine verrauschte Messung der Bodenfarbe (0=weiß, 1=rot, 2=grün). Sie ist mit der Wahrscheinlichkeit `color_sensor_quality` (Standard 0.8) korrekt.  
- `cnn_prediction`: Ein Tupel `(Klassenname, Wahrscheinlichkeit)` mit der Vorhersage des CNN für das aktuelle Feld (`dog`, `flower` oder `background`). Sie wird in **jedem Schritt** berechnet, auch auf Feldern ohne Objekt, aber **nur, wenn der Partikelfilter aktiv ist** (`use_particle_filter=True`, Standard) und ein Modell geladen wurde.  
- `cnn_probs`: Die Wahrscheinlichkeiten aller drei Klassen in der Reihenfolge `[dog, flower, background]` (gleiche Bedingungen wie `cnn_prediction`).  
- `estimated_pos`: Die Schätzung des Partikelfilters (nur mit `use_particle_filter=True`): `cell_pos` ist das wahrscheinlichste Feld `[zeile, spalte]`, `float_pos` der gewichtete Mittelwert aller Partikel.  
- `particles` und `show_particles`: Die Partikelpositionen für die Darstellung (nur mit `render=True` und `show_particles=True`).  
- `reached_goal` und `caught_by_ghost`: `True`, wenn die Episode dadurch endet. Die Schlüssel gibt es nur in diesem Fall.  
