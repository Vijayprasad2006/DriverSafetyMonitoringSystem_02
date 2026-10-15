"""Unit tests for EmotionClassifier using local model artifact and synthetic inputs."""

import os
import pytest
import numpy as np

from src.models.emotion_classifier import (
    EmotionClassifier,
    CANONICAL_BLENDSHAPE_NAMES,
)


@pytest.fixture(scope="module")
def classifier():
    model_path = "models/sklearn_model.joblib"
    if not os.path.exists(model_path):
        pytest.skip(f"Model file {model_path} does not exist.")
    return EmotionClassifier(model_path=model_path, confidence_threshold=0.30)


def test_classifier_initialization(classifier):
    assert len(classifier.classes) == 7
    assert "happy" in classifier.classes
    assert "neutral" in classifier.classes
    assert classifier.n_features == 52
    assert len(classifier.feature_names) == 52


def test_extract_features(classifier):
    # Empty blendshape dict should produce zeros
    zeros = classifier.extract_features({})
    assert zeros.shape == (1, 52)
    assert np.all(zeros == 0.0)

    # Dictionary with specific activations
    sample_dict = {
        "mouthSmileLeft": 0.85,
        "mouthSmileRight": 0.82,
        "browInnerUp": 0.45
    }
    vec = classifier.extract_features(sample_dict)
    assert vec.shape == (1, 52)
    # Check that smile feature has 0.85
    smile_idx = classifier.feature_names.index("mouthSmileLeft")
    assert vec.iloc[0, smile_idx] == pytest.approx(0.85)


def test_predict_with_smile_features(classifier):
    # Strong smile activation
    smile_dict = {
        "mouthSmileLeft": 0.95,
        "mouthSmileRight": 0.95,
        "cheekPuff": 0.60
    }
    result = classifier.predict(smile_dict)
    assert "emotion" in result
    assert "confidence" in result
    assert "probabilities" in result
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["probabilities"]) == 7


def test_predict_uncertain_or_none(classifier):
    res_none = classifier.predict(None)
    assert res_none["emotion"] == "Uncertain"
    assert res_none["confidence"] == 0.0
