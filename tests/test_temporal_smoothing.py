"""Unit tests for TemporalSmoother and EmotionSmoother."""

import pytest
from src.detection.temporal_smoothing import TemporalSmoother, EmotionSmoother


def test_temporal_smoother_scalar():
    smoother = TemporalSmoother(window_size=3)
    assert smoother.get_current() == 0.0

    v1 = smoother.update(10.0)
    assert v1 == pytest.approx(10.0)

    v2 = smoother.update(20.0)
    assert v2 == pytest.approx(15.0)

    v3 = smoother.update(30.0)
    assert v3 == pytest.approx(20.0)

    # Window shifts (drops 10.0)
    v4 = smoother.update(40.0)
    assert v4 == pytest.approx(30.0) # (20 + 30 + 40) / 3 = 30.0


def test_temporal_smoother_reset():
    smoother = TemporalSmoother(window_size=5)
    smoother.update(5.0)
    smoother.reset()
    assert smoother.get_current() == 0.0


def test_emotion_smoother_majority():
    smoother = EmotionSmoother(window_size=5, min_majority_ratio=0.6)

    # Feed sequence: happy, happy, angry (brief glitch), happy, happy
    smoother.update("happy", {"happy": 0.8, "angry": 0.2})
    smoother.update("happy", {"happy": 0.8, "angry": 0.2})
    # Glitch frame:
    glitch_res = smoother.update("angry", {"happy": 0.2, "angry": 0.8})
    # Despite one angry frame, happy should dominate
    assert glitch_res["smoothed_emotion"] == "happy"

    smoother.update("happy", {"happy": 0.9, "angry": 0.1})
    res_final = smoother.update("happy", {"happy": 0.9, "angry": 0.1})
    assert res_final["smoothed_emotion"] == "happy"
