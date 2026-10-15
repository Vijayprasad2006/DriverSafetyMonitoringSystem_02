"""Camera-free unit tests for the shared detection library.

Drives DrowsinessDetector with a fake extractor that yields synthetic 68-point
faces, so the full state machine is exercised without a webcam or dlib model.

Run:  python -m pytest tests/ -q      (or)      python tests/test_detector.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import DrowsinessDetector, DetectorConfig  # noqa: E402
from src.geometry import mouth_aspect_ratio, head_drop_ratio  # noqa: E402


class FakeExtractor:
    """Stand-in for LandmarkExtractor; returns whatever face is set on it."""
    shape = None

    def extract(self, gray):
        return self.shape


def make_face(ear_close=False, mouth_open=False, chin_y=190):
    sh = np.zeros((68, 2), float)
    for base in (36, 42):                       # left & right eyes
        sh[base] = [base, 100]
        sh[base + 3] = [base + 12, 100]
        v = 1 if ear_close else 6
        sh[base + 1] = [base + 4, 100 - v]; sh[base + 5] = [base + 4, 100 + v]
        sh[base + 2] = [base + 8, 100 - v]; sh[base + 4] = [base + 8, 100 + v]
    sh[48] = [55, 160]; sh[54] = [95, 160]      # mouth corners
    o = 25 if mouth_open else 2
    sh[50] = [70, 150]; sh[58] = [70, 150 + o]
    sh[52] = [80, 150]; sh[56] = [80, 150 + o]
    sh[30] = [75, 120]; sh[8] = [75, chin_y]    # nose tip, chin
    return sh


def _fresh():
    fx = FakeExtractor()
    cfg = DetectorConfig(alarm_seconds=0.2, yawn_seconds=0.2,
                         nod_seconds=0.2, perclos_window=5)
    return fx, DrowsinessDetector(config=cfg, extractor=fx)


def _settle_awake(fx, det, t):
    fx.shape = make_face()
    r = None
    for _ in range(30):
        r = det.process(None, t); t += 0.05
    return r, t


# ---- geometry ------------------------------------------------------------
def test_mar_separates_open_and_closed_mouth():
    assert mouth_aspect_ratio(make_face(mouth_open=True)) > 0.6
    assert mouth_aspect_ratio(make_face(mouth_open=False)) < 0.2


def test_head_drop_ratio_falls_when_nodding():
    upright = head_drop_ratio(make_face(chin_y=190))
    nodded = head_drop_ratio(make_face(chin_y=150))
    assert nodded < upright


# ---- state machine -------------------------------------------------------
def test_awake_when_alert():
    fx, det = _fresh()
    r, _ = _settle_awake(fx, det, 1000.0)
    assert r.status == "awake" and not r.alarm


def test_eyes_closed_triggers_drowsy_and_counts_episode():
    fx, det = _fresh()
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = make_face(ear_close=True)
    r = None
    for _ in range(10):
        r = det.process(None, t); t += 0.05
    assert r.status == "drowsy"
    assert r.alarm_reason == "EYES CLOSED"
    assert r.episodes == 1


def test_yawn_counts_and_flags_fatigue():
    fx, det = _fresh()
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = make_face(mouth_open=True)
    r = None
    for _ in range(10):
        r = det.process(None, t); t += 0.05
    assert r.yawns == 1
    assert r.status == "fatigue"


def test_head_drop_triggers_alarm():
    fx, det = _fresh()
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = make_face(chin_y=150)
    r = None
    for _ in range(10):
        r = det.process(None, t); t += 0.05
    assert r.status == "drowsy"
    assert r.alarm_reason == "HEAD DROP"


def test_no_face_is_safe():
    fx, det = _fresh()
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = None
    r = det.process(None, t)
    assert r.status == "no_face" and not r.alarm


# ---- fusion --------------------------------------------------------------
def test_fusion_off_ignores_yolo_signal():
    fx, det = _fresh()
    fx.shape = make_face()                       # eyes OPEN by EAR
    r = det.process(None, 1000.0, yolo_closed=True)   # YOLO says closed
    assert not r.eyes_closed                     # fusion disabled -> EAR wins
    assert r.eye_source == "landmark"


def test_fusion_or_alerts_when_only_yolo_sees_closed():
    fx, det = _fresh()
    det.config.fusion_enabled = True
    det.config.fusion_mode = "or"
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = make_face()                       # eyes OPEN by EAR
    r = None
    for _ in range(10):                          # but YOLO reports closed
        r = det.process(None, t, yolo_closed=True); t += 0.05
    assert r.eyes_closed and r.eye_source == "fused"
    assert r.alarm_reason == "EYES CLOSED"


def test_fusion_and_requires_both():
    fx, det = _fresh()
    det.config.fusion_enabled = True
    det.config.fusion_mode = "and"
    fx.shape = make_face()                       # EAR open
    r = det.process(None, 1000.0, yolo_closed=True)
    assert not r.eyes_closed                      # AND -> not closed


def test_fusion_yolo_only_when_face_lost():
    fx, det = _fresh()
    det.config.fusion_enabled = True
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = None                              # dlib lost the face
    r = None
    for _ in range(10):
        r = det.process(None, t, yolo_closed=True); t += 0.05
    assert not r.face_found
    assert r.eyes_closed and r.eye_source == "yolo"
    assert r.status == "drowsy"                   # YOLO alone still catches microsleep


# ---- escalation + event log ---------------------------------------------
def test_alarm_escalates_with_duration():
    fx, det = _fresh()
    det.config.escalate_step = 1.0          # a level per second
    det.config.max_alarm_level = 3
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = make_face(ear_close=True)
    levels = []
    for _ in range(80):                     # ~4 s of sustained closure at dt=0.05
        r = det.process(None, t); t += 0.05
        levels.append(r.alarm_level)
    assert max(levels) == 3                  # ramps to the cap
    assert levels[-1] >= levels[0]           # non-decreasing while sustained


def test_event_log_records_and_closes_episode():
    fx, det = _fresh()
    det.config.perclos_enabled = False       # isolate the eye-closure episode
    _, t = _settle_awake(fx, det, 1000.0)
    fx.shape = make_face(ear_close=True)     # trigger an episode
    for _ in range(10):
        det.process(None, t); t += 0.05
    assert len(det.events) == 1
    assert det.events[0]["reason"] == "EYES CLOSED"
    assert det.events[0]["end"] is None      # still ongoing
    fx.shape = make_face()                    # wake up -> episode closes
    for _ in range(5):
        det.process(None, t); t += 0.05
    assert det.events[0]["end"] is not None
    assert det.events[0]["duration"] > 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
