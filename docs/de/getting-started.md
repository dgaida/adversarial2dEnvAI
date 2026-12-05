# Erste Schritte

Willkommen bei `custom_grid_env`! Diese Seite hilft dir dabei, dich schnell in der Umgebung zurechtzufinden.

## Die Konzepte

Die Umgebung simuliert ein Gitter, in dem ein Agent navigieren muss. Dabei spielen folgende Komponenten eine zentrale Rolle:

1.  **AgentInterface**: Die primäre Schnittstelle für deine KI-Agenten. Sie kapselt die Umgebung, den Geist und den Partikelfilter.  
2.  **Partikelfilter**: Ein Mechanismus zur Schätzung der Agentenposition, falls diese nicht exakt bekannt ist (Lokalisierung).  
3.  **CNN-Klassifizierung**: Ein neuronales Netz, das Bilder der Gitterzellen verarbeitet, um Objekte wie Hunde oder Blumen zu erkennen.  

## Ein einfaches Beispiel

Hier ist ein minimales Skript, um einen Agenten mit zufälligen Bewegungen zu starten:

```python
from custom_grid_env.interface import AgentInterface
from custom_grid_env.agents.random_player_agent import RandomPlayerAgent

# Interface initialisieren
interface = AgentInterface(render=True)
obs = interface.reset()

# Agent erstellen
agent = RandomPlayerAgent(interface.get_action_space())

# Episode ausführen
for _ in range(100):
    action = agent.get_action(obs)
    obs, reward, done, info = interface.step(action)
    if done:
        break

interface.close()
```

## Empfohlener Lernpfad

Die Themen bauen aufeinander auf. Wenn du neu einsteigst, arbeite sie in dieser Reihenfolge durch: Lies zuerst die Seite in der Doku und probiere danach das Notebook aus.

| # | Thema | Doku | Notebook |
| :--- | :--- | :--- | :--- |
| 1 | Die Umgebung kennenlernen | [Umgebung](usage/environment.md), [Spielablauf](usage/gameplay.md), [Beobachtungen](usage/observations.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Environment_Demo.ipynb) |
| 2 | Value Iteration: planen, wenn das Modell bekannt ist | [Tutorial](tutorial/value_iteration.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Value_Iteration.ipynb) |
| 3 | Q-Learning: aus Erfahrung lernen | [Tutorial](tutorial/q_learning.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Q_Learning.ipynb) |
| 4 | Adversariale Suche: Minimax und Expectimax gegen den Geist | [Tutorial](tutorial/adversarial_search.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Adversarial_Search_Demo.ipynb) |
| 5 | CNN: Gegenstände auf den Feldern erkennen | [Tutorial](tutorial/cnn.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/CNN_Training.ipynb) |
| 6 | Partikelfilter: die Position des Agenten schätzen | [Tutorial](tutorial/particle_filter.md), [Lokalisierung](usage/localization.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Particle_Filter_Demo.ipynb) |
| 7 | Task Planning: Aufgaben in natürlicher Sprache | [Tutorial](tutorial/task_planning.md) | [![Open In Colab](../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/Colab_GUI_Demo.ipynb) |

Das Notebook aus Schritt 7 (interaktive GUI) vereint alle Themen in einem Dashboard. Zum Ausprobieren eignet es sich jederzeit; nur das Task Planning braucht einen [API-Key für KI Connect](tutorial/task_planning.md#api-key-einrichten).
