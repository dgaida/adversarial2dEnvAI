# Fehlerbehebung

Hier findest du Lösungen für häufige Probleme.

## Installation bricht beim Bauen von pygame ab
Meldungen wie `Unable to run "sdl-config"` oder `Failed to build pygame` bedeuten, dass für deine Python-Version kein fertiges pygame-Paket existiert und pip versucht, pygame selbst zu kompilieren. Das passiert aktuell mit **Python 3.14**. Mit der aktuellen Version dieses Pakets bricht pip stattdessen schon vorher mit der Meldung `requires a different Python` ab.

Lösung: Installiere **Python 3.12** (oder 3.10 bis 3.13), lege damit eine neue virtuelle Umgebung an und installiere das Paket erneut:

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Mit Anaconda: `conda env create -f environment.yml` legt automatisch eine Umgebung mit Python 3.12 an.

## Viele Meldungen von TensorFlow beim Start
Beim Import erscheinen Zeilen wie `oneDNN custom operations are on`, `This TensorFlow binary is optimized to use available CPU instructions` oder `Could not load dynamic library 'libcudart.so.12'`. Das sind Hinweise, keine Fehler: TensorFlow sucht eine Grafikkarte, findet keine und rechnet auf der CPU. Das CNN funktioniert trotzdem.

Ausblenden kannst du sie mit zwei Umgebungsvariablen, die **vor** dem ersten Import gesetzt sein müssen:

```python
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # nur noch echte Fehler anzeigen
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # oneDNN abschalten, samt Hinweis

from custom_grid_env.interface import AgentInterface
```

Im Notebook wirkt das nur, solange TensorFlow noch nicht geladen ist. Starte sonst den Kernel neu und führe diese Zelle zuerst aus.

## Der Start dauert einige Sekunden
`import custom_grid_env` lädt TensorFlow für das CNN und dauert deshalb einige Sekunden. Jedes neue `AgentInterface` lädt außerdem das CNN-Modell. Das ist normal.

Erzeuge das `AgentInterface` deshalb einmal und starte neue Episoden mit `reset()`, statt für jede Episode ein neues Interface anzulegen.

## Kein Pygame-Fenster (Colab, WSL, Server)
Ein Fenster erscheint nur, wenn `render=True` gesetzt ist (Standard) und der Rechner eine grafische Oberfläche hat.

- **Google Colab, SSH oder Server**: Dort gibt es keinen Bildschirm. pygame zeichnet dann unsichtbar. Das aktuelle Bild bekommst du mit `frame = interface.env.render()` als NumPy-Array und zeigst es mit `plt.imshow(frame)` an, so wie in den Notebooks.  
- **WSL**: Fenster erscheinen nur mit WSLg, das in aktuellen WSL-Versionen enthalten ist. Aktualisiere WSL gegebenenfalls in Windows mit `wsl --update`.  
- **Fehler `No available video device`** (ältere pygame-Versionen): Setze vor dem Erzeugen des `AgentInterface` `os.environ["SDL_VIDEODRIVER"] = "dummy"`. Dann wird ohne Fenster gezeichnet und `interface.env.render()` liefert weiterhin das Bild.  

## Task Planning: „LLMClient not initialized“
Die Meldungen `GROQ_API_KEY not found for groq provider` und `LLMClient not initialized` bedeuten, dass kein API-Key für das Sprachmodell gefunden wurde. Wie du einen Key anlegst und hinterlegst, steht im [Task-Planning-Tutorial](tutorial/task_planning.md#api-key-einrichten).
