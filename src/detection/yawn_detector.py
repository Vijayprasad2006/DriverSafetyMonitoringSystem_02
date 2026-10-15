"""Yawning detection engine with sustained duration filtering and event counting."""

from collections import deque
import time
from typing import Any, Deque, Dict, Optional

from src.utils.logging_config import setup_logger

logger = setup_logger("YawnDetector")


class YawnDetector:
    """
    Detects yawning events by tracking sustained Mouth Aspect Ratio (MAR).
    Distinguishes prolonged yawning from brief conversational mouth opening.
    """

    def __init__(
        self,
        mar_threshold: float = 0.65,
        min_yawn_duration_seconds: float = 1.8,
        yawn_cooldown_seconds: float = 3.0,
        rolling_window_seconds: float = 60.0
    ):
        self.mar_threshold = mar_threshold
        self.min_yawn_duration = min_yawn_duration_seconds
        self.cooldown = yawn_cooldown_seconds
        self.rolling_window = rolling_window_seconds

        self.yawn_start_time: Optional[float] = None
        self.last_yawn_event_time: float = -100.0
        self.yawn_in_progress: bool = False
        self.total_yawn_count: int = 0
        self.yawn_timestamps: Deque[float] = deque(maxlen=100)

    def update(
        self,
        mar: float,
        timestamp: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Updates the yawning detector with the current frame's MAR.
        """
        t = time.time() if timestamp is None else float(timestamp)
        new_event = False
        current_open_duration = 0.0

        is_wide_open = mar >= self.mar_threshold

        if is_wide_open:
            if self.yawn_start_time is None:
                self.yawn_start_time = t
            current_open_duration = t - self.yawn_start_time

            # Trigger yawn event if open duration exceeds threshold and cooldown has elapsed
            if (
                current_open_duration >= self.min_yawn_duration
                and not self.yawn_in_progress
                and (t - self.last_yawn_event_time) >= self.cooldown
            ):
                self.total_yawn_count += 1
                self.last_yawn_event_time = t
                self.yawn_timestamps.append(t)
                self.yawn_in_progress = True
                new_event = True
                logger.info(f"Yawn event #{self.total_yawn_count} detected (duration >= {current_open_duration:.1f}s).")

        else:
            # Mouth closed or normal
            self.yawn_start_time = None
            self.yawn_in_progress = False

        # Prune older yawns outside rolling window
        cutoff = t - self.rolling_window
        while self.yawn_timestamps and self.yawn_timestamps[0] < cutoff:
            self.yawn_timestamps.popleft()

        return {
            "mar": round(mar, 4),
            "is_yawning": self.yawn_in_progress,
            "current_yawn_duration": round(current_open_duration, 2),
            "total_yawns": self.total_yawn_count,
            "yawns_last_60s": len(self.yawn_timestamps),
            "new_yawn_event": new_event
        }

    def reset(self) -> None:
        """Resets all detector state."""
        self.yawn_start_time = None
        self.last_yawn_event_time = -100.0
        self.yawn_in_progress = False
        self.total_yawn_count = 0
        self.yawn_timestamps.clear()
