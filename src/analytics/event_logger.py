"""Privacy-preserving in-memory event logger for driver monitoring sessions."""

from dataclasses import asdict, dataclass
from datetime import datetime
import time
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class MonitoringEvent:
    """Represents a single monitored event."""
    timestamp: float
    time_str: str
    event_type: str
    severity: str
    description: str
    value: float = 0.0


class EventLogger:
    """Logs and manages fatigue and behavioral events during a session."""

    def __init__(self, max_events: int = 500):
        self.max_events = max_events
        self.events: List[MonitoringEvent] = []

    def log_event(
        self,
        event_type: str,
        severity: str,
        description: str,
        value: float = 0.0,
        timestamp: Optional[float] = None
    ) -> MonitoringEvent:
        """Records an event with formatted timestamp."""
        t = time.time() if timestamp is None else float(timestamp)
        dt = datetime.fromtimestamp(t).strftime("%H:%M:%S")

        event = MonitoringEvent(
            timestamp=t,
            time_str=dt,
            event_type=event_type,
            severity=severity,
            description=description,
            value=round(value, 3)
        )
        self.events.append(event)
        if len(self.events) > self.max_events:
            self.events.pop(0)

        return event

    def to_dataframe(self) -> pd.DataFrame:
        """Converts event log to a Pandas DataFrame."""
        if not self.events:
            return pd.DataFrame(columns=["Time", "Event Type", "Severity", "Description", "Value"])
        
        data = [{
            "Time": e.time_str,
            "Event Type": e.event_type,
            "Severity": e.severity,
            "Description": e.description,
            "Value": e.value
        } for e in reversed(self.events)]
        return pd.DataFrame(data)

    def get_recent_events(self, n: int = 10) -> List[Dict[str, Any]]:
        """Returns the n most recent events as dicts."""
        return [asdict(e) for e in reversed(self.events[-n:])]

    def clear(self) -> None:
        """Clears the event log."""
        self.events.clear()
