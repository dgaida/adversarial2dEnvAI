# Beobachtungen (Observations)

## Struktur

Die Beobachtung ist ein verschachteltes Dictionary:

- `current_cell`: Info über die aktuelle Zelle (Farbe, Gegenstände, Ziel-Status, Text).  
- `neighbors`: Erreichbarkeit und Farbe der 4 Nachbarzellen.  
- `ghost_relative_pos`: Relative Position des Geistes zum Agenten `[row_diff, col_diff]`.  

## Details

| Feld | Typ | Beschreibung |
|-------|------|-------------|
| `colour` | int | 0=weiß, 1=rot, 2=grün |
| `is_goal` | int | 1 wenn Zielzelle, sonst 0 |
| `accessible` | int | 1 wenn begehbar, 0 wenn durch Wand oder Rand blockiert |

!!! note "`colour` und `color`"
    Beobachtung und Gitter verwenden die britische Schreibweise `colour` (z. B. `obs["current_cell"]["colour"]`, `env.grid[r, c]["colour"]`). Der Farbsensor verwendet die amerikanische Schreibweise `color` (`color_sensor_quality`, `info["color_measurement"]`). Gemeint ist beides Mal dasselbe; die Namen bleiben aus Kompatibilitätsgründen unverändert.

## Info Dictionary

Zusätzlich zu den Beobachtungen gibt das Environment ein `info` Dictionary zurück, das folgende zusätzliche Informationen enthalten kann:

- `cnn_prediction`: Ein Tupel `(Klassenname, Wahrscheinlichkeit)` mit der Vorhersage des CNN für das aktuelle Feld (`dog`, `flower` oder `background`). Sie wird in **jedem Schritt** berechnet, auch auf Feldern ohne Objekt, aber **nur, wenn der Partikelfilter aktiv ist** (`use_particle_filter=True`, Standard) und ein Modell geladen wurde.  
- `cnn_probs`: Die Wahrscheinlichkeiten aller drei Klassen in der Reihenfolge `[dog, flower, background]` (gleiche Bedingungen wie `cnn_prediction`).  
- `color_measurement`: Eine verrauschte Messung der Bodenfarbe (0=weiß, 1=rot, 2=grün). Der Sensor ist zu 80% korrekt.  
- `intended_action`: Die vom Agenten beabsichtigte Aktion.  
- `actual_action`: Die tatsächlich ausgeführte Aktion (kann bei Rutschen abweichen).  
