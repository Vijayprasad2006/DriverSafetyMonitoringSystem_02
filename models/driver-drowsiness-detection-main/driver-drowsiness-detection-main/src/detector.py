"""UI-agnostic multi-signal drowsiness detector.

Owns all the fatigue logic (eye closure, yawning, head-nod, PERCLOS) and per-run
state. Callers feed it grayscale frames + a timestamp and render the result
however they like (Streamlit, an OpenCV window, headless logging, tests).

Optional sensor fusion: callers may also pass a YOLO eye-closure signal
(`yolo_closed`) per frame. When fusion is enabled the eye-closure decision
combines the landmark EAR signal with YOLO, and — importantly — YOLO alone can
still drive eye-closure/PERCLOS when dlib fails to find the face (glasses, head
pose, low light). The core has no ultralytics dependency; the caller runs YOLO.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import eye_aspect_ratio, mouth_aspect_ratio, head_drop_ratio
from .landmarks import LandmarkExtractor


@dataclass
class DetectorConfig:
    # Eye closure
    ear_thresh: float = 0.25
    alarm_seconds: float = 1.5
    # Yawn
    yawn_enabled: bool = True
    mar_thresh: float = 0.60
    yawn_seconds: float = 1.2
    # Head-nod (self-calibrating)
    nod_enabled: bool = True
    nod_sensitivity: float = 0.18       # fractional drop below upright baseline
    nod_seconds: float = 1.2
    # PERCLOS (rolling % eye closure)
    perclos_enabled: bool = True
    perclos_window: float = 30.0
    perclos_thresh: float = 0.20
    # Fusion with an external YOLO eye detector
    fusion_enabled: bool = False
    fusion_mode: str = "or"             # "or" (sensitive) | "and" (conservative)
    # Alarm escalation
    escalate_step: float = 2.0          # seconds of sustained alarm per level
    max_alarm_level: int = 3


@dataclass
class FrameResult:
    face_found: bool = False
    ear: Optional[float] = None
    mar: Optional[float] = None
    head_drop_pct: float = 0.0
    perclos: float = 0.0
    eyes_closed: bool = False
    yawning: bool = False
    head_down: bool = False
    status: str = "no_face"             # no_face | awake | fatigue | drowsy
    alarm: bool = False
    alarm_reason: Optional[str] = None  # EYES CLOSED | HEAD DROP | HIGH PERCLOS
    episodes: int = 0
    yawns: int = 0
    eye_source: Optional[str] = None    # landmark | yolo | fused | None
    alarm_level: int = 0                # 0 = no alarm; ramps 1..max_alarm_level
    alarm_elapsed: float = 0.0          # seconds the current alarm has been active
    # landmark slices for drawing (None when no face)
    left_eye: Optional[np.ndarray] = None
    right_eye: Optional[np.ndarray] = None
    mouth: Optional[np.ndarray] = None


class DrowsinessDetector:
    def __init__(self, config: Optional[DetectorConfig] = None,
                 extractor: Optional[LandmarkExtractor] = None):
        self.config = config or DetectorConfig()
        self.extractor = extractor or LandmarkExtractor()
        self.episodes = 0
        self.yawns = 0
        self.events = []                 # [{start, reason, end, duration}] — U6 episode log
        self._head_baseline = None
        self.reset_runtime()

    # -- lifecycle ---------------------------------------------------------
    def reset_runtime(self):
        """Clear per-run timers/buffers (call when (re)starting a session)."""
        self._eye_closed_since = None
        self._head_down_since = None
        self._yawn_open_since = None
        self._yawning = False
        self._alarm_latch = False
        self._alarm_since = None
        self._perclos_buf = deque()

    def reset_counts(self):
        self.episodes = 0
        self.yawns = 0
        self.events = []

    def _close_open_event(self, now):
        """On a falling alarm edge, stamp the end/duration of the last episode."""
        if self._alarm_latch and self.events and self.events[-1]["end"] is None:
            self.events[-1]["end"] = now
            self.events[-1]["duration"] = now - self.events[-1]["start"]
        self._alarm_latch = False
        self._alarm_since = None

    def _no_eye_evidence(self, now=None):
        if now is not None:
            self._close_open_event(now)
        else:
            self._alarm_latch = False
            self._alarm_since = None
        self._eye_closed_since = None
        self._head_down_since = None
        self._yawn_open_since = None
        self._yawning = False
        return FrameResult(face_found=False, status="no_face",
                           episodes=self.episodes, yawns=self.yawns)

    # -- per-frame ---------------------------------------------------------
    def process(self, gray, now, yolo_closed: Optional[bool] = None) -> FrameResult:
        cfg = self.config
        shape = self.extractor.extract(gray)
        landmarks = shape is not None
        use_yolo = cfg.fusion_enabled and yolo_closed is not None

        ear = mar = drop = None
        left_eye = right_eye = mouth = None
        ear_closed = None

        if landmarks:
            left_eye, right_eye = shape[36:42], shape[42:48]
            ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
            mar = mouth_aspect_ratio(shape)
            drop = head_drop_ratio(shape)
            mouth = shape[48:60]
            ear_closed = ear < cfg.ear_thresh

        # ---- Fuse eye-closure evidence ----
        if ear_closed is None and not use_yolo:
            return self._no_eye_evidence(now)       # neither modality has eyes

        if ear_closed is None:                       # dlib lost the face -> YOLO only
            eyes_closed = bool(yolo_closed)
            eye_source = "yolo"
        elif not use_yolo:                           # landmarks only (default)
            eyes_closed = ear_closed
            eye_source = "landmark"
        else:                                        # both available -> fuse
            eyes_closed = (ear_closed and yolo_closed) if cfg.fusion_mode == "and" \
                else (ear_closed or yolo_closed)
            eye_source = "fused"

        # ---- Yawn (needs landmarks) ----
        if landmarks and cfg.yawn_enabled and mar > cfg.mar_thresh:
            if self._yawn_open_since is None:
                self._yawn_open_since = now
            if not self._yawning and now - self._yawn_open_since >= cfg.yawn_seconds:
                self.yawns += 1
                self._yawning = True
        else:
            self._yawn_open_since = None
            self._yawning = False

        # ---- Head-nod (needs landmarks; self-calibrating) ----
        head_drop_pct = 0.0
        head_down = False
        if landmarks and cfg.nod_enabled and drop is not None:
            if self._head_baseline:
                head_drop_pct = max(0.0, (self._head_baseline - drop) / self._head_baseline)
            head_down = self._head_baseline is not None and head_drop_pct > cfg.nod_sensitivity
            if not eyes_closed and not head_down:
                self._head_baseline = drop if self._head_baseline is None \
                    else 0.97 * self._head_baseline + 0.03 * drop

        # ---- PERCLOS rolling window ----
        perclos = 0.0
        if cfg.perclos_enabled:
            self._perclos_buf.append((now, eyes_closed))
            while self._perclos_buf and now - self._perclos_buf[0][0] > cfg.perclos_window:
                self._perclos_buf.popleft()
            if self._perclos_buf:
                perclos = sum(c for _, c in self._perclos_buf) / len(self._perclos_buf)

        # ---- Sustained microsleep timers ----
        self._eye_closed_since = (self._eye_closed_since or now) if eyes_closed else None
        self._head_down_since = (self._head_down_since or now) if head_down else None

        eye_alarm = self._eye_closed_since and now - self._eye_closed_since >= cfg.alarm_seconds
        nod_alarm = self._head_down_since and now - self._head_down_since >= cfg.nod_seconds
        perclos_alarm = (cfg.perclos_enabled and perclos >= cfg.perclos_thresh
                         and len(self._perclos_buf) > 10)

        alarm = bool(eye_alarm or nod_alarm or perclos_alarm)
        reason = None
        alarm_level = 0
        alarm_elapsed = 0.0
        if alarm:
            reason = ("EYES CLOSED" if eye_alarm else
                      "HEAD DROP" if nod_alarm else "HIGH PERCLOS")
            if not self._alarm_latch:                # rising edge -> new episode
                self.episodes += 1
                self._alarm_latch = True
                self._alarm_since = now
                self.events.append({"start": now, "reason": reason,
                                    "end": None, "duration": None})
            alarm_elapsed = now - self._alarm_since
            alarm_level = min(cfg.max_alarm_level, 1 + int(alarm_elapsed / cfg.escalate_step))
        else:
            self._close_open_event(now)              # falling edge -> stamp duration

        fatigue = self._yawning or perclos >= cfg.perclos_thresh * 0.7
        status = "drowsy" if alarm else ("fatigue" if fatigue else "awake")

        return FrameResult(
            face_found=landmarks, ear=ear, mar=mar, head_drop_pct=head_drop_pct,
            perclos=perclos, eyes_closed=eyes_closed, yawning=self._yawning,
            head_down=head_down, status=status, alarm=alarm, alarm_reason=reason,
            episodes=self.episodes, yawns=self.yawns, eye_source=eye_source,
            alarm_level=alarm_level, alarm_elapsed=alarm_elapsed,
            left_eye=left_eye, right_eye=right_eye, mouth=mouth,
        )
