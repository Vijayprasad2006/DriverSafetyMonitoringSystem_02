"""Alert manager module supporting visual advisories and non-blocking audio alerts."""

from enum import Enum
import threading
import time
from typing import Any, Dict, List, Optional

from src.utils.logging_config import setup_logger

logger = setup_logger("AlertManager")


class AlertSeverity(str, Enum):
    """Alert severity categories."""
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class AlertManager:
    """
    Manages visual and advisory audible alerts with cooldown enforcement
    and asynchronous, non-blocking execution.
    """

    def __init__(
        self,
        audio_enabled: bool = True,
        cooldown_seconds: float = 3.0,
        beep_frequency_hz: int = 1000,
        beep_duration_ms: int = 500
    ):
        self.audio_enabled = audio_enabled
        self.cooldown_seconds = cooldown_seconds
        self.beep_frequency_hz = beep_frequency_hz
        self.beep_duration_ms = beep_duration_ms

        self.last_alert_time: float = -100.0
        self.last_alert_message: str = ""
        self.last_severity: AlertSeverity = AlertSeverity.INFO
        self.is_dismissed: bool = False
        self._sound_thread: Optional[threading.Thread] = None

    def _play_sound_worker(self) -> None:
        """Asynchronously triggers sound using platform-appropriate mechanism."""
        try:
            import platform
            if platform.system() == "Windows":
                import winsound
                winsound.Beep(self.beep_frequency_hz, self.beep_duration_ms)
            else:
                # Terminal bell / fallback on non-Windows
                print("\a", end="", flush=True)
        except Exception as e:
            logger.debug(f"Audio playback skipped or unsupported: {e}")

    def trigger_alert(
        self,
        severity: AlertSeverity,
        message: str,
        timestamp: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Triggers an alert if cooldown period has passed.
        
        Returns:
            Dict containing:
                'triggered': bool
                'severity': str
                'message': str
                'audio_played': bool
        """
        t = time.time() if timestamp is None else float(timestamp)

        # Check cooldown
        time_since_last = t - self.last_alert_time
        if time_since_last < self.cooldown_seconds:
            return {
                "triggered": False,
                "severity": self.last_severity.value,
                "message": self.last_message_text,
                "audio_played": False,
                "in_cooldown": True
            }

        self.last_alert_time = t
        self.last_severity = severity
        self.last_message_text = message
        self.is_dismissed = False

        audio_played = False
        if self.audio_enabled and severity == AlertSeverity.CRITICAL:
            try:
                self._sound_thread = threading.Thread(
                    target=self._play_sound_worker,
                    daemon=True
                )
                self._sound_thread.start()
                audio_played = True
            except Exception as e:
                logger.warning(f"Could not spawn sound thread: {e}")

        logger.info(f"[{severity.value}] Advisory Alert: {message}")

        return {
            "triggered": True,
            "severity": severity.value,
            "message": message,
            "audio_played": audio_played,
            "in_cooldown": False
        }

    @property
    def last_message_text(self) -> str:
        return getattr(self, "_last_msg", "")

    @last_message_text.setter
    def last_message_text(self, val: str) -> None:
        self._last_msg = val

    def dismiss(self) -> None:
        """Dismisses the current active warning banner."""
        self.is_dismissed = True

    def reset(self) -> None:
        """Resets the alert manager state."""
        self.last_alert_time = -100.0
        self.last_message_text = ""
        self.last_severity = AlertSeverity.INFO
        self.is_dismissed = False
