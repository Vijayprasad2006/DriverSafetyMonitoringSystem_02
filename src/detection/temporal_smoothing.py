"""Temporal smoothing module for stabilizing predictions and metric signals."""

from collections import Counter, deque
from typing import Any, Dict, List, Optional, Union
import numpy as np


class TemporalSmoother:
    """Sliding-window temporal filter for scalar metrics (EAR, MAR, etc.)."""

    def __init__(self, window_size: int = 5):
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)

    def update(self, val: float) -> float:
        """Adds a new scalar value and returns the moving average."""
        if val is not None and not np.isnan(val):
            self.buffer.append(float(val))
        if not self.buffer:
            return 0.0
        return float(np.mean(self.buffer))

    def get_current(self) -> float:
        """Returns the current smoothed average without adding a new value."""
        if not self.buffer:
            return 0.0
        return float(np.mean(self.buffer))

    def reset(self) -> None:
        """Clears the buffer."""
        self.buffer.clear()


class EmotionSmoother:
    """Temporal filter for stabilizing categorical expression predictions and probabilities."""

    def __init__(self, window_size: int = 7, min_majority_ratio: float = 0.5):
        self.window_size = window_size
        self.min_majority_ratio = min_majority_ratio
        self.emotion_buffer = deque(maxlen=window_size)
        self.prob_buffer = deque(maxlen=window_size)

    def update(
        self,
        predicted_emotion: str,
        probabilities: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Updates the emotion history and returns the temporally smoothed prediction.
        """
        if predicted_emotion:
            self.emotion_buffer.append(predicted_emotion)
        if probabilities:
            self.prob_buffer.append(probabilities)

        if not self.emotion_buffer:
            return {
                "smoothed_emotion": "Uncertain",
                "confidence": 0.0,
                "probabilities": {}
            }

        # Average probabilities across window if available
        avg_probs: Dict[str, float] = {}
        if self.prob_buffer:
            all_classes = set().union(*(p.keys() for p in self.prob_buffer))
            for c in all_classes:
                vals = [p[c] for p in self.prob_buffer if c in p]
                avg_probs[c] = round(float(np.mean(vals)), 4) if vals else 0.0

        # Majority vote among non-Uncertain predictions if possible
        valid_emotions = [e for e in self.emotion_buffer if e != "Uncertain"]
        if not valid_emotions:
            return {
                "smoothed_emotion": "Uncertain",
                "confidence": 0.0,
                "probabilities": avg_probs
            }

        counts = Counter(valid_emotions)
        most_common_emotion, count = counts.most_common(1)[0]
        ratio = count / len(self.emotion_buffer)

        # If probability history exists, extract confidence of the winning class
        conf = avg_probs.get(most_common_emotion, float(ratio))

        # Check majority requirement
        smoothed_emotion = most_common_emotion if ratio >= self.min_majority_ratio else "Uncertain"

        return {
            "smoothed_emotion": smoothed_emotion,
            "confidence": round(conf, 4),
            "probabilities": avg_probs
        }

    def reset(self) -> None:
        """Resets both buffers."""
        self.emotion_buffer.clear()
        self.prob_buffer.clear()
