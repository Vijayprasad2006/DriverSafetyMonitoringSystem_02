"""Validation utilities for user configuration, sensor inputs, and data limits."""

from typing import Any, Dict, List, Optional
import numpy as np


def validate_ear_threshold(val: float) -> float:
    """Validates that EAR threshold is within plausible biological bounds (0.05 - 0.50)."""
    if not isinstance(val, (int, float)):
        raise TypeError(f"EAR threshold must be numeric, got {type(val).__name__}")
    if not (0.05 <= val <= 0.50):
        raise ValueError(f"EAR threshold must be between 0.05 and 0.50, got {val}")
    return float(val)


def validate_mar_threshold(val: float) -> float:
    """Validates that MAR threshold is within plausible mouth opening bounds (0.20 - 1.50)."""
    if not isinstance(val, (int, float)):
        raise TypeError(f"MAR threshold must be numeric, got {type(val).__name__}")
    if not (0.20 <= val <= 1.50):
        raise ValueError(f"MAR threshold must be between 0.20 and 1.50, got {val}")
    return float(val)


def validate_duration(val: float, name: str = "duration", min_val: float = 0.1, max_val: float = 30.0) -> float:
    """Validates duration in seconds."""
    if not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(val).__name__}")
    if not (min_val <= val <= max_val):
        raise ValueError(f"{name} must be between {min_val} and {max_val} seconds, got {val}")
    return float(val)


def validate_blendshapes(blendshape_dict: Dict[str, float], expected_keys: List[str]) -> np.ndarray:
    """Validates and arranges blendshape dictionary into an ordered feature array."""
    if not isinstance(blendshape_dict, dict):
        raise TypeError(f"Expected blendshape dict, got {type(blendshape_dict).__name__}")
    
    features = []
    for key in expected_keys:
        val = blendshape_dict.get(key, 0.0)
        # Clamp values between 0.0 and 1.0
        val = max(0.0, min(1.0, float(val)))
        features.append(val)
        
    return np.array(features, dtype=np.float32).reshape(1, -1)
