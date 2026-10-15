"""Unit tests for model loading and error handling."""

import os
import pytest
from src.models.model_loader import load_emotion_model
from src.vision.face_landmarks import FaceLandmarkerWrapper
from src.utils.validation import validate_ear_threshold, validate_mar_threshold


def test_load_local_emotion_model():
    model_path = "models/sklearn_model.joblib"
    if not os.path.exists(model_path):
        pytest.skip("Local model not found.")
    model = load_emotion_model(local_path=model_path)
    assert model is not None
    assert hasattr(model, "predict")
    assert hasattr(model, "classes_")


def test_missing_face_landmarker_task_raises_error():
    with pytest.raises(FileNotFoundError):
        FaceLandmarkerWrapper(model_path="non_existent_model.task")


def test_validate_ear_threshold():
    assert validate_ear_threshold(0.25) == 0.25
    with pytest.raises(ValueError):
        validate_ear_threshold(0.01) # too low
    with pytest.raises(ValueError):
        validate_ear_threshold(0.80) # too high
    with pytest.raises(TypeError):
        validate_ear_threshold("invalid")


def test_validate_mar_threshold():
    assert validate_mar_threshold(0.65) == 0.65
    with pytest.raises(ValueError):
        validate_mar_threshold(0.05)
    with pytest.raises(TypeError):
        validate_mar_threshold(None)
