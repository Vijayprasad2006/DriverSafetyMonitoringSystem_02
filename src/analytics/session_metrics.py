"""Session analytics and summary telemetry metrics."""

from collections import Counter
import time
from typing import Any, Dict, List, Optional
import numpy as np


class SessionMetrics:
    """Aggregates continuous telemetry and computes summary session KPIs."""

    def __init__(self):
        self.start_time: float = time.time()
        self.total_frames: int = 0
        self.valid_face_frames: int = 0
        self.ear_history: List[float] = []
        self.perclos_history: List[float] = []
        self.mar_history: List[float] = []
        self.emotion_counts: Counter = Counter()
        self.max_closure_duration: float = 0.0

    def record_frame(
        self,
        ear: float,
        mar: float,
        perclos: float,
        closure_duration: float,
        is_face_valid: bool,
        emotion: str
    ) -> None:
        """Records telemetry for a single processed frame."""
        self.total_frames += 1
        if is_face_valid:
            self.valid_face_frames += 1
            if ear > 0.0:
                self.ear_history.append(ear)
            if mar > 0.0:
                self.mar_history.append(mar)
            self.perclos_history.append(perclos)
            if emotion and emotion != "Uncertain":
                self.emotion_counts[emotion] += 1
            if closure_duration > self.max_closure_duration:
                self.max_closure_duration = closure_duration

    def get_summary(self, current_time: Optional[float] = None) -> Dict[str, Any]:
        """Computes summary statistics for the monitoring session."""
        now = time.time() if current_time is None else float(current_time)
        duration_sec = max(1.0, now - self.start_time)

        face_tracking_ratio = (
            self.valid_face_frames / self.total_frames if self.total_frames > 0 else 0.0
        )
        avg_ear = float(np.mean(self.ear_history)) if self.ear_history else 0.0
        avg_mar = float(np.mean(self.mar_history)) if self.mar_history else 0.0
        avg_perclos = float(np.mean(self.perclos_history)) if self.perclos_history else 0.0

        dominant_emotion = (
            self.emotion_counts.most_common(1)[0][0] if self.emotion_counts else "None"
        )

        return {
            "session_duration_seconds": round(duration_sec, 1),
            "session_duration_str": time.strftime("%H:%M:%S", time.gmtime(duration_sec)),
            "total_frames": self.total_frames,
            "valid_face_frames": self.valid_face_frames,
            "face_tracking_ratio": round(face_tracking_ratio, 3),
            "avg_ear": round(avg_ear, 3),
            "avg_mar": round(avg_mar, 3),
            "avg_perclos": round(avg_perclos, 3),
            "max_closure_duration": round(self.max_closure_duration, 2),
            "dominant_emotion": dominant_emotion,
            "emotion_distribution": dict(self.emotion_counts)
        }

    def reset(self) -> None:
        """Resets all session tracking."""
        self.start_time = time.time()
        self.total_frames = 0
        self.valid_face_frames = 0
        self.ear_history.clear()
        self.perclos_history.clear()
        self.mar_history.clear()
        self.emotion_counts.clear()
        self.max_closure_duration = 0.0
