import os
import numpy as np
import pytest
from tensorflow import keras

from custom_grid_env import sensors
from custom_grid_env.sensors import DEFAULT_MODEL_PATH, VisionSensor


def test_vision_sensor_init():
    sensor = VisionSensor()
    # Should at least have class names defined
    assert sensor.class_names == ["dog", "flower", "background"]
    # Model might or might not be loaded depending on environment,
    # but the logic should not crash.


def test_vision_sensor_predict_no_model(monkeypatch, tmp_path):
    # A missing default model only disables vision.
    monkeypatch.setattr(sensors, "DEFAULT_MODEL_PATH", str(tmp_path / "missing.keras"))
    sensor = VisionSensor()
    assert sensor.model is None
    result = sensor.predict({"colour": 0, "items": []})
    assert result is None


def test_vision_sensor_broken_default_model_disables_vision(monkeypatch, tmp_path):
    broken = tmp_path / "broken.keras"
    broken.write_text("not a keras model")
    monkeypatch.setattr(sensors, "DEFAULT_MODEL_PATH", str(broken))
    assert VisionSensor().model is None


def test_vision_sensor_explicit_missing_path_raises(tmp_path):
    # An explicitly requested model must not be silently ignored.
    with pytest.raises(FileNotFoundError):
        VisionSensor(model_path=str(tmp_path / "missing.keras"))


def test_vision_sensor_explicit_path_loads_model():
    sensor = VisionSensor(model_path=DEFAULT_MODEL_PATH)
    assert sensor.model is not None
    result = sensor.predict({"colour": 0, "items": ["dog"]})
    assert result["prediction"][0] in sensor.class_names
    assert len(result["probs"]) == len(sensor.class_names)


def test_vision_sensor_rejects_wrong_number_of_outputs(tmp_path):
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(64, 64, 3)),
            keras.layers.Flatten(),
            keras.layers.Dense(2),
        ]
    )
    path = tmp_path / "two_classes.keras"
    model.save(path)

    with pytest.raises(ValueError, match="2 outputs"):
        VisionSensor(model_path=str(path))


def test_vision_sensor_drawing():
    sensor = VisionSensor()
    import pygame

    if not pygame.get_init():
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    surface = pygame.Surface((64, 64))
    cell = {"colour": 1, "items": ["dog"]}
    sensor._draw_cell_for_cnn(cell, surface)

    # Check that it's not all white (meaning something was drawn)
    arr = pygame.surfarray.array3d(surface)
    assert not np.all(arr == 255)
