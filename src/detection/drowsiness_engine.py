"""Drowsiness and fatigue detection engine with temporal PERCLOS, blink counting, and hysteresis."""

from collections import deque
from enum import Enum
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np

from src.utils.logging_config import setup_logger

logger = setup_logger("DrowsinessEngine")


class FatigueState(str, Enum):
    """Fatigue state machine outputs."""
    ALERT = "ALERT"
    POSSIBLE_FATIGUE = "POSSIBLE FATIGUE"
    HIGH_DROWSINESS_RISK = "HIGH DROWSINESS RISK"
    INSUFFICIENT_VISUAL_DATA = "INSUFFICIENT VISUAL DATA"


class DrowsinessEngine:
    """
    Temporal drowsiness detection engine based on Eye Aspect Ratio (EAR),
    prolonged closure duration, blink frequency, and rolling PERCLOS.
    """

    def __init__(
        self,
        ear_threshold: float = 0.22,
        prolonged_closure_seconds: float = 1.5,
        warning_closure_seconds: float = 1.0,
        blink_max_seconds: float = 0.4,
        perclos_window_seconds: float = 30.0,
        perclos_warning_threshold: float = 0.15,
        perclos_critical_threshold: float = 0.20,
        recovery_frames_required: int = 10,
    ):
        self.ear_threshold = ear_threshold
        self.prolonged_closure_seconds = prolonged_closure_seconds
        self.warning_closure_seconds = warning_closure_seconds
        self.blink_max_seconds = blink_max_seconds
        self.perclos_window_seconds = perclos_window_seconds
        self.perclos_warning_threshold = perclos_warning_threshold
        self.perclos_critical_threshold = perclos_critical_threshold
        self.recovery_frames_required = recovery_frames_required

        # Temporal buffers
        self.closure_start_time: Optional[float] = None
        self.blink_count: int = 0
        self.blink_timestamps: Deque[float] = deque(maxlen=200)
        self.prolonged_closure_events: int = 0
        
        # PERCLOS tracking: stores (timestamp, is_closed: bool, is_valid: bool)
        self.observation_window: Deque[Tuple[float, bool, bool]] = deque(maxlen=2000)

        # Recovery hysteresis
        self.consecutive_open_frames: int = 0
        self.current_state: FatigueState = FatigueState.ALERT

        # Calibration state
        self.is_calibrating: bool = False
        self.calibration_samples: List[float] = []
        self.calibrated_baseline: Optional[float] = None

    def start_calibration(self) -> None:
        """Begins EAR baseline calibration."""
        self.is_calibrating = True
        self.calibration_samples.clear()
        logger.info("Started EAR calibration.")

    def finish_calibration(self) -> float:
        """Finishes calibration and updates EAR threshold (baseline * 0.70)."""
        self.is_calibrating = False
        if len(self.calibration_samples) > 10:
            self.calibrated_baseline = float(np.median(self.calibration_samples))
            # Set closed threshold to 70% of open-eye baseline
            self.ear_threshold = max(0.15, min(0.35, round(self.calibrated_baseline * 0.70, 3)))
            logger.info(
                f"Calibration completed: Baseline={self.calibrated_baseline:.3f}, "
                f"New Threshold={self.ear_threshold:.3f}"
            )
        return self.ear_threshold

    def calculate_perclos(self, current_time: float) -> Tuple[float, float]:
        """
        Calculates PERCLOS: proportion of valid observations where eyes were closed
        over the sliding window. Also returns observation quality ratio.
        
        Returns:
            Tuple[float, float]: (perclos_ratio, observation_validity_ratio)
        """
        cutoff = current_time - self.perclos_window_seconds

        # Prune older observations
        while self.observation_window and self.observation_window[0][0] < cutoff:
            self.observation_window.popleft()

        if not self.observation_window:
            return 0.0, 0.0

        total_obs = len(self.observation_window)
        valid_obs = [obs for obs in self.observation_window if obs[2]]
        
        if not valid_obs:
            return 0.0, 0.0

        valid_ratio = len(valid_obs) / total_obs
        closed_count = sum(1 for obs in valid_obs if obs[1])
        perclos = closed_count / len(valid_obs)

        return float(perclos), float(valid_ratio)

    def calculate_blink_rate(self, current_time: float) -> float:
        """Computes blinks per minute over a 60-second sliding window."""
        cutoff = current_time - 60.0
        while self.blink_timestamps and self.blink_timestamps[0] < cutoff:
            self.blink_timestamps.popleft()
        return float(len(self.blink_timestamps))

    def update(
        self,
        ear: float,
        is_face_valid: bool,
        timestamp: Optional[float] = None,
        is_nodding: bool = False,
        yawn_active: bool = False
    ) -> Dict[str, Any]:
        """
        Updates the drowsiness state machine with current frame observations.
        """
        t = time.time() if timestamp is None else float(timestamp)

        if not is_face_valid:
            self.observation_window.append((t, False, False))
            self.closure_start_time = None
            self.consecutive_open_frames = 0
            self.current_state = FatigueState.INSUFFICIENT_VISUAL_DATA
            perclos, valid_ratio = self.calculate_perclos(t)
            return {
                "state": self.current_state,
                "closure_duration": 0.0,
                "perclos": round(perclos, 4),
                "observation_quality": round(valid_ratio, 4),
                "blink_count": self.blink_count,
                "blink_rate_bpm": self.calculate_blink_rate(t),
                "prolonged_closure_events": self.prolonged_closure_events,
                "ear_threshold": self.ear_threshold
            }

        # Calibration collection
        if self.is_calibrating and ear > 0.10:
            self.calibration_samples.append(ear)

        is_closed = ear < self.ear_threshold
        self.observation_window.append((t, is_closed, True))

        current_closure_duration = 0.0

        if is_closed:
            self.consecutive_open_frames = 0
            if self.closure_start_time is None:
                self.closure_start_time = t
            current_closure_duration = t - self.closure_start_time
        else:
            self.consecutive_open_frames += 1
            if self.closure_start_time is not None:
                closed_duration = t - self.closure_start_time
                self.closure_start_time = None
                
                # Check if it was a natural blink
                if closed_duration <= self.blink_max_seconds:
                    self.blink_count += 1
                    self.blink_timestamps.append(t)
                elif closed_duration >= self.prolonged_closure_seconds:
                    self.prolonged_closure_events += 1

        perclos, valid_ratio = self.calculate_perclos(t)
        blink_rate = self.calculate_blink_rate(t)

        # Only evaluate PERCLOS if window has sufficient observations (e.g., >= 30 frames or span >= 5.0s)
        time_span = (self.observation_window[-1][0] - self.observation_window[0][0]) if self.observation_window else 0.0
        has_sufficient_perclos_data = len(self.observation_window) >= 30 and time_span >= 5.0

        # Fatigue state machine logic
        if current_closure_duration >= self.prolonged_closure_seconds:
            new_state = FatigueState.HIGH_DROWSINESS_RISK
        elif has_sufficient_perclos_data and perclos >= self.perclos_critical_threshold:
            new_state = FatigueState.HIGH_DROWSINESS_RISK
        elif is_nodding and current_closure_duration >= self.warning_closure_seconds:
            new_state = FatigueState.HIGH_DROWSINESS_RISK
        elif current_closure_duration >= self.warning_closure_seconds:
            new_state = FatigueState.POSSIBLE_FATIGUE
        elif (has_sufficient_perclos_data and perclos >= self.perclos_warning_threshold) or yawn_active:
            new_state = FatigueState.POSSIBLE_FATIGUE
        else:
            # Hysteresis for recovery
            if self.current_state == FatigueState.HIGH_DROWSINESS_RISK:
                if self.consecutive_open_frames >= self.recovery_frames_required:
                    new_state = FatigueState.ALERT
                else:
                    new_state = FatigueState.HIGH_DROWSINESS_RISK
            else:
                new_state = FatigueState.ALERT

        self.current_state = new_state

        return {
            "state": self.current_state,
            "closure_duration": round(current_closure_duration, 2),
            "perclos": round(perclos, 4),
            "observation_quality": round(valid_ratio, 4),
            "blink_count": self.blink_count,
            "blink_rate_bpm": blink_rate,
            "prolonged_closure_events": self.prolonged_closure_events,
            "ear_threshold": self.ear_threshold
        }

    def reset(self) -> None:
        """Resets all metrics and buffers."""
        self.closure_start_time = None
        self.blink_count = 0
        self.blink_timestamps.clear()
        self.prolonged_closure_events = 0
        self.observation_window.clear()
        self.consecutive_open_frames = 0
        self.current_state = FatigueState.ALERT
