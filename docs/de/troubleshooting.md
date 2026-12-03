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

## Pygame Fenster öffnet sich nicht
Stelle sicher, dass `render=True` im `AgentInterface` gesetzt ist und Pygame korrekt installiert wurde.
