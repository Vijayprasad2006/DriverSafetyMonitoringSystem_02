"""Unit tests for DrowsinessEngine: eye closure, blink counting, PERCLOS, and state transitions."""

import pytest
from src.detection.drowsiness_engine import DrowsinessEngine, FatigueState


def test_drowsiness_engine_alert_state():
    engine = DrowsinessEngine(ear_threshold=0.22)
    # Feed 10 frames with open eyes (EAR = 0.30)
    for i in range(10):
        res = engine.update(ear=0.30, is_face_valid=True, timestamp=float(i))
    assert res["state"] == FatigueState.ALERT
    assert res["blink_count"] == 0
    assert res["perclos"] == 0.0


def test_drowsiness_engine_blink_detection():
    engine = DrowsinessEngine(ear_threshold=0.22, blink_max_seconds=0.4)
    # Eyes open at t=0
    engine.update(ear=0.30, is_face_valid=True, timestamp=0.0)
    # Eyes close at t=0.10
    engine.update(ear=0.15, is_face_valid=True, timestamp=0.10)
    # Eyes close at t=0.20
    engine.update(ear=0.15, is_face_valid=True, timestamp=0.20)
    # Eyes reopen at t=0.30 (blink duration = 0.20s <= 0.4s)
    res = engine.update(ear=0.30, is_face_valid=True, timestamp=0.30)

    assert res["blink_count"] == 1
    assert res["state"] == FatigueState.ALERT


def test_drowsiness_engine_prolonged_closure():
    engine = DrowsinessEngine(
        ear_threshold=0.22,
        prolonged_closure_seconds=1.5,
        warning_closure_seconds=1.0
    )
    # Eyes close at t=1.0
    res1 = engine.update(ear=0.10, is_face_valid=True, timestamp=1.0)
    assert res1["state"] == FatigueState.ALERT

    # Still closed at t=2.1 (duration 1.1s -> POSSIBLE FATIGUE)
    res2 = engine.update(ear=0.10, is_face_valid=True, timestamp=2.1)
    assert res2["state"] == FatigueState.POSSIBLE_FATIGUE

    # Still closed at t=2.6 (duration 1.6s -> HIGH DROWSINESS RISK)
    res3 = engine.update(ear=0.10, is_face_valid=True, timestamp=2.6)
    assert res3["state"] == FatigueState.HIGH_DROWSINESS_RISK
    assert res3["closure_duration"] == pytest.approx(1.6)


def test_drowsiness_engine_recovery_hysteresis():
    engine = DrowsinessEngine(
        ear_threshold=0.22,
        prolonged_closure_seconds=1.5,
        recovery_frames_required=5
    )
    # Prolonged closure at t=0 to t=2.0
    engine.update(ear=0.10, is_face_valid=True, timestamp=0.0)
    res = engine.update(ear=0.10, is_face_valid=True, timestamp=2.0)
    assert res["state"] == FatigueState.HIGH_DROWSINESS_RISK

    # Re-open eyes: for 3 frames, state must stay in HIGH_DROWSINESS_RISK due to hysteresis
    for i in range(1, 4):
        res_rec = engine.update(ear=0.35, is_face_valid=True, timestamp=2.0 + i * 0.1)
        assert res_rec["state"] == FatigueState.HIGH_DROWSINESS_RISK

    # On 5th frame of open eyes, state recovers to ALERT
    res_rec5 = engine.update(ear=0.35, is_face_valid=True, timestamp=2.5)
    res_rec6 = engine.update(ear=0.35, is_face_valid=True, timestamp=2.6)
    assert res_rec6["state"] == FatigueState.ALERT


def test_drowsiness_engine_insufficient_visual_data():
    engine = DrowsinessEngine()
    res = engine.update(ear=0.0, is_face_valid=False, timestamp=1.0)
    assert res["state"] == FatigueState.INSUFFICIENT_VISUAL_DATA
