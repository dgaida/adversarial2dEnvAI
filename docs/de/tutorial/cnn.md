# Tutorial: Training eines CNN zur Objekterkennung

Dieses Tutorial erklärt, wie man ein einfaches Convolutional Neural Network (CNN) trainiert, um Objekte in der CustomGrid-Umgebung zu klassifizieren. Dies ist ein idealer Einstieg für Studierende, um die Grundlagen von Computer Vision und deren Integration in Software-Systeme zu erlernen.

## Überblick

In unserer Umgebung kann der Agent auf "Hunde" (dogs) und "Blumen" (flowers) treffen. Während die Umgebung intern weiß, um welches Objekt es sich handelt, nutzen wir ein CNN, um die Objekte basierend auf ihrer visuellen Darstellung zu "sehen" und zu klassifizieren.

Der Prozess besteht aus drei Hauptschritten:  
1. **Datengenerierung**: Erstellung eines Bilddatensatzes.  
2. **Training**: Das neuronale Netz lehren, Muster zu erkennen.  
3. **Integration**: Nutzung des trainierten Modells in der Umgebung.  

### Interaktives Lernen

Sie können dieses Tutorial interaktiv mit Google Colab verfolgen:
[![Open In Colab](../../assets/colab-badge.svg)](https://colab.research.google.com/github/dgaida/adversarial2dEnvAI/blob/master/notebooks/CNN_Training.ipynb)

## 1. Datengenerierung

Bevor wir ein Modell trainieren können, benötigen wir Daten. Wir nutzen `src/custom_grid_env/cnn_tutorial/data_generation.py`, um prozedural Bilder mit einer Auflösung von 64x64 Pixeln zu erstellen.

### Funktionsweise:  
- **Verschiedene Hintergründe**: Um das Modell robust zu machen, generieren wir die Objekte auf weißem, rot-schraffiertem und grün-schraffiertem Hintergrund.  
- **Zufälligkeit**: Wir fügen kleine zufällige Verschiebungen der Position des Hundes oder der Blume hinzu.  
- **Ausgabe**: Die Bilder werden in den Verzeichnissen `data/dog/`, `data/flower/` und `data/background/` gespeichert. Die Klasse `background` enthält leere Felder sowie Felder mit Noten oder Text.  

Um die Daten zu generieren, führen Sie folgenden Befehl aus:
```bash
python src/custom_grid_env/cnn_tutorial/data_generation.py
```

## 2. Training des neuronalen Netzes

Die Trainingslogik befindet sich in `src/custom_grid_env/cnn_tutorial/train.py`. Wir verwenden **TensorFlow** und **Keras**, um unser Modell aufzubauen und zu trainieren.

### Die CNN-Architektur
Ein CNN ist speziell für die Verarbeitung von Pixeldaten konzipiert. Unser einfaches Modell nutzt folgende Schichten:  
- **Conv2D**: Diese Schicht "schiebt" Filter über das Bild, um Merkmale wie Kanten oder Formen zu erkennen.  
- **MaxPooling2D**: Dies reduziert die räumliche Größe der Darstellung, was das Modell schneller und robuster gegenüber kleinen Verschiebungen macht.  
- **Flatten**: Wandelt die 2D-Feature-Maps in einen 1D-Vektor um.  
Am Ende nutzen wir eine 'softmax'-Aktivierung, um Wahrscheinlichkeiten für jede Klasse (Hund, Blume oder Hintergrund) zu erhalten.

### Wichtige Konzepte für Studierende:  
- **Normalisierung**: Wir teilen die Pixelwerte (0-255) durch 255, um sie auf den Bereich [0, 1] zu skalieren. Dies hilft dem neuronalen Netz, schneller zu lernen.  
- **Train/Validation Split**: Wir behalten 20% der Daten zurück, um das Modell mit Bildern zu testen, die es während des Trainings nicht gesehen hat. Dies zeigt uns, ob das Modell "überfittet" (auswendig lernt) oder tatsächlich verallgemeinert.  

Um das Training zu starten, führen Sie aus:
```bash
python src/custom_grid_env/cnn_tutorial/train.py
```

Das Skript speichert das trainierte Modell als `model.keras` im aktuellen Verzeichnis. Mit `--output <pfad>` wählen Sie einen anderen Speicherort.

## 3. Bewertung der Ergebnisse

Nach dem Training speichert das Skript zwei Diagramme im Verzeichnis `results/`:  
- **training_metrics.png**: Zeigt, wie sich Genauigkeit (Accuracy) und Fehlerwert (Loss) über die Zeit verändert haben. Idealerweise sollte die Genauigkeit steigen und der Fehler sinken.  
- **confusion_matrix.png**: Zeigt, wo das Modell Fehler gemacht hat (z. B. wie viele Blumen fälschlicherweise als Hunde klassifiziert wurden).  

## 4. Integration in die Umgebung

Die Vorhersage übernimmt der `VisionSensor` in `src/custom_grid_env/sensors.py`. Das `AgentInterface` ruft ihn in jedem Schritt auf, solange der Partikelfilter aktiv ist (`use_particle_filter=True`, Standard):  
1. Der Sensor zeichnet das aktuelle Feld (Hintergrundfarbe und, falls vorhanden, Hund oder Blume) in ein 64x64-Pixel-Bild.  
2. Er übergibt dieses Bild an das CNN.  
3. Das CNN liefert Wahrscheinlichkeiten für alle drei Klassen (`dog`, `flower`, `background`). Sie landen in `info["cnn_probs"]`, die wahrscheinlichste Klasse in `info["cnn_prediction"]`.  
4. Der Partikelfilter nutzt die Wahrscheinlichkeiten als Messung (Sensormodus `cnn` oder `both`), und der Renderer zeigt die Vorhersage im Info-Panel an.  

### Eigenes Modell verwenden

Ohne weitere Angabe nutzt die Umgebung das vortrainierte Modell, das mit dem Paket ausgeliefert wird. Ihr selbst trainiertes Modell übergeben Sie mit `vision_model_path`:

```python
from custom_grid_env.interface import AgentInterface

interface = AgentInterface(vision_model_path="model.keras")
```

Das Modell muss genau drei Ausgaben in der Reihenfolge `dog`, `flower`, `background` haben. Existiert die Datei nicht oder passt die Anzahl der Ausgaben nicht, bricht das `AgentInterface` mit einer Fehlermeldung ab, statt still ohne Ihr Modell weiterzulaufen.

---

### Übungen für Studierende:  
1. **Daten anpassen**: Ändern Sie `line_spacing` in `data_generation.py` und beobachten Sie die Auswirkungen auf das Training.  
2. **Modell experimentieren**: Füge eine weitere `Conv2D`-Schicht in `train.py` hinzu und vergleiche die Genauigkeit.  
3. **Hyperparameter**: Ändern Sie die Anzahl der `epochs` oder die `batch_size` und analysieren Sie die Trainingskurven.  
