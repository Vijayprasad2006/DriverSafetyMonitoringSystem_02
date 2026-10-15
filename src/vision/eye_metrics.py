"""Eye metrics computation module: Eye Aspect Ratio (EAR) and openness classification."""

import math
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class EyeState(str, Enum):
    """Categorical eye openness states."""
    OPEN = "OPEN"
    PARTIALLY_CLOSED = "PARTIALLY_CLOSED"
    CLOSED = "CLOSED"
    UNKNOWN = "UNKNOWN"


# Canonical MediaPipe FaceMesh Landmark Indices for 6-point Eye Aspect Ratio
# Left eye (subject's left eye): [p1, p2, p3, p4, p5, p6]
# p1: outer corner (362), p4: inner corner (263)
# p2: upper top 1 (385), p3: upper top 2 (387)
# p5: lower bottom 2 (380), p6: lower bottom 1 (373)
LEFT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]

# Right eye (subject's right eye): [p1, p2, p3, p4, p5, p6]
# p1: outer corner (33), p4: inner corner (133)
# p2: upper top 1 (160), p3: upper top 2 (158)
# p5: lower bottom 2 (144), p6: lower bottom 1 (153)
RIGHT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]


def euclidean_distance(p1: Union[Tuple[float, float], np.ndarray, List[float]], 
                       p2: Union[Tuple[float, float], np.ndarray, List[float]]) -> float:
    """Calculates 2D or 3D Euclidean distance between two points."""
    x1, y1 = p1[0], p1[1]
    x2, y2 = p2[0], p2[1]
    if len(p1) >= 3 and len(p2) >= 3:
        z1, z2 = p1[2], p2[2]
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def calculate_ear(eye_points: List[Union[Tuple[float, ...], np.ndarray]]) -> float:
    """
    Computes standard 6-point Eye Aspect Ratio (EAR).
    
    Formula:
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
        
    Args:
        eye_points: List of 6 points [p1, p2, p3, p4, p5, p6] in normalized or pixel coordinates.
        
    Returns:
        float: Computed EAR, or 0.0 if points are degenerate or eye width is zero.
    """
    if len(eye_points) < 6:
        return 0.0

    p1, p2, p3, p4, p5, p6 = eye_points[:6]

    # Vertical distances
    d_v1 = euclidean_distance(p2, p6)
    d_v2 = euclidean_distance(p3, p5)

    # Horizontal distance
    d_h = euclidean_distance(p1, p4)

    if d_h <= 1e-6:
        return 0.0

    ear = (d_v1 + d_v2) / (2.0 * d_h)
    return float(ear)


def compute_eye_metrics(
    landmarks: Union[List[Any], np.ndarray],
    closed_threshold: float = 0.22,
    partial_threshold: float = 0.26,
    strategy: str = "mean"
) -> Dict[str, Union[float, EyeState]]:
    """
    Computes Left EAR, Right EAR, Combined EAR, and Eye State from facial landmarks.
    
    Args:
        landmarks: Complete list of landmarks (at least 468/478 points), each having (x, y) or [x, y].
        closed_threshold: EAR threshold below which eyes are classified as CLOSED.
        partial_threshold: EAR threshold below which eyes are PARTIALLY_CLOSED.
        strategy: 'mean' (average of both eyes) or 'min' (minimum of both eyes, more sensitive).
        
    Returns:
        Dict with keys:
            'left_ear': float
            'right_ear': float
            'combined_ear': float
            'state': EyeState
    """
    if landmarks is None or len(landmarks) < 468:
        return {
            "left_ear": 0.0,
            "right_ear": 0.0,
            "combined_ear": 0.0,
            "state": EyeState.UNKNOWN
        }

    def get_pt(idx: int):
        pt = landmarks[idx]
        if hasattr(pt, 'x') and hasattr(pt, 'y'):
            z = getattr(pt, 'z', 0.0)
            return (pt.x, pt.y, z)
        return (pt[0], pt[1], pt[2] if len(pt) > 2 else 0.0)

    left_pts = [get_pt(i) for i in LEFT_EYE_LANDMARKS]
    right_pts = [get_pt(i) for i in RIGHT_EYE_LANDMARKS]

    left_ear = calculate_ear(left_pts)
    right_ear = calculate_ear(right_pts)

    if strategy == "min":
        combined_ear = min(left_ear, right_ear)
    else:
        combined_ear = (left_ear + right_ear) / 2.0

    if combined_ear < closed_threshold:
        state = EyeState.CLOSED
    elif combined_ear < partial_threshold:
        state = EyeState.PARTIALLY_CLOSED
    else:
        state = EyeState.OPEN

    return {
        "left_ear": round(left_ear, 4),
        "right_ear": round(right_ear, 4),
        "combined_ear": round(combined_ear, 4),
        "state": state
    }
