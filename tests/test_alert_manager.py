"""Unit tests for AlertManager, EventLogger, and SessionMetrics."""

import pytest
from src.alerts.alert_manager import AlertManager, AlertSeverity
from src.analytics.event_logger import EventLogger
from src.analytics.session_metrics import SessionMetrics


def test_alert_manager_trigger_and_cooldown():
    # Audio disabled to test logic cleanly
    manager = AlertManager(audio_enabled=False, cooldown_seconds=2.0)

    # First alert at t=0
    res1 = manager.trigger_alert(AlertSeverity.WARNING, "Check eyes", timestamp=0.0)
    assert res1["triggered"] is True
    assert res1["in_cooldown"] is False

    # Second alert at t=1.0 (within cooldown)
    res2 = manager.trigger_alert(AlertSeverity.CRITICAL, "Drowsiness alert", timestamp=1.0)
    assert res2["triggered"] is False
    assert res2["in_cooldown"] is True

    # Third alert at t=2.5 (after cooldown)
    res3 = manager.trigger_alert(AlertSeverity.CRITICAL, "Drowsiness alert", timestamp=2.5)
    assert res3["triggered"] is True
    assert res3["in_cooldown"] is False


def test_event_logger_record_and_df():
    logger = EventLogger(max_events=10)
    logger.log_event("PROLONGED_CLOSURE", "CRITICAL", "Eyes shut 2.0s", value=2.0, timestamp=100.0)
    logger.log_event("YAWN", "WARNING", "Yawn #1", value=0.75, timestamp=105.0)

    assert len(logger.events) == 2
    df = logger.to_dataframe()
    assert len(df) == 2
    assert "Event Type" in df.columns
    assert df.iloc[0]["Event Type"] == "YAWN" # Recent event first


def test_session_metrics_summary():
    metrics = SessionMetrics()
    metrics.start_time = 0.0

    # 10 frames, 8 valid with eyes open and happy emotion
    for _ in range(8):
        metrics.record_frame(
            ear=0.30,
            mar=0.20,
            perclos=0.05,
            closure_duration=0.0,
            is_face_valid=True,
            emotion="happy"
        )
    # 2 invalid frames
    for _ in range(2):
        metrics.record_frame(
            ear=0.0,
            mar=0.0,
            perclos=0.0,
            closure_duration=0.0,
            is_face_valid=False,
            emotion=""
        )

    summary = metrics.get_summary(current_time=10.0)
    assert summary["total_frames"] == 10
    assert summary["valid_face_frames"] == 8
    assert summary["face_tracking_ratio"] == 0.8
    assert summary["dominant_emotion"] == "happy"
    assert summary["avg_ear"] == pytest.approx(0.30)
