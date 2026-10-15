"""Unit tests for YawnDetector: duration thresholding, speech rejection, and event counting."""

import pytest
from src.detection.yawn_detector import YawnDetector


def test_yawn_detector_speech_rejection():
    detector = YawnDetector(mar_threshold=0.65, min_yawn_duration_seconds=1.8)
    # Speech: mouth opens for 0.4 seconds and closes
    detector.update(mar=0.30, timestamp=0.0)
    detector.update(mar=0.75, timestamp=0.1)
    detector.update(mar=0.80, timestamp=0.3)
    res = detector.update(mar=0.30, timestamp=0.5)

    assert res["total_yawns"] == 0
    assert not res["is_yawning"]
    assert not res["new_yawn_event"]


def test_yawn_detector_true_yawn():
    detector = YawnDetector(
        mar_threshold=0.65,
        min_yawn_duration_seconds=1.8,
        yawn_cooldown_seconds=3.0
    )
    # Yawn: mouth opens at t=1.0 and remains open until t=3.0 (2.0s duration >= 1.8s)
    detector.update(mar=0.25, timestamp=0.0)
    detector.update(mar=0.70, timestamp=1.0)
    detector.update(mar=0.75, timestamp=2.0)
    res_trigger = detector.update(mar=0.80, timestamp=2.9)

    assert res_trigger["new_yawn_event"] is True
    assert res_trigger["total_yawns"] == 1
    assert res_trigger["is_yawning"] is True

    # Mouth closes at t=3.5
    res_close = detector.update(mar=0.20, timestamp=3.5)
    assert res_close["is_yawning"] is False
    assert res_close["total_yawns"] == 1


def test_yawn_detector_cooldown():
    detector = YawnDetector(
        mar_threshold=0.65,
        min_yawn_duration_seconds=1.0,
        yawn_cooldown_seconds=4.0
    )
    # First yawn
    detector.update(mar=0.70, timestamp=0.0)
    detector.update(mar=0.70, timestamp=1.2) # triggers yawn #1
    detector.update(mar=0.20, timestamp=1.5)

    assert detector.total_yawn_count == 1

    # Second open mouth within cooldown (< 4.0s from t=1.2)
    detector.update(mar=0.70, timestamp=2.0)
    detector.update(mar=0.70, timestamp=3.5) # cannot trigger yet due to cooldown
    assert detector.total_yawn_count == 1
    detector.update(mar=0.20, timestamp=4.0) # mouth closes

    # After cooldown elapsed (> 5.2s), new yawn starts at 6.0
    detector.update(mar=0.70, timestamp=6.0)
    res = detector.update(mar=0.70, timestamp=7.2) # duration = 1.2s >= 1.0s
    assert detector.total_yawn_count == 2
    assert res["new_yawn_event"] is True
