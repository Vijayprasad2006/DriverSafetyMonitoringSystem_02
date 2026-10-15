"""Mouth metrics computation module: Mouth Aspect Ratio (MAR) and yawning indicator."""

import math
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from src.vision.eye_metrics import euclidean_distance


class MouthState(str, Enum):
    """Categorical mouth states."""
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    YAWN = "YAWN"
    UNKNOWN = "UNKNOWN"


# Canonical MediaPipe FaceMesh Landmark Indices for Mouth Aspect Ratio (MAR)
# Lip outer corners: Left (61), Right (291)
# Lip inner corners: Left (78), Right (308)
# Vertical points:
# Upper outer center (0), Lower outer center (17)
# Upper inner center (13), Lower inner center (14)
# Additional vertical pairs: (82, 87), (312, 317)
MOUTH_LEFT_CORNER = 78
MOUTH_RIGHT_CORNER = 308
MOUTH_TOP_CENTER = 13
MOUTH_BOTTOM_CENTER = 14
MOUTH_TOP_LEFT = 82
MOUTH_BOTTOM_LEFT = 87
MOUTH_TOP_RIGHT = 312
MOUTH_BOTTOM_RIGHT = 317


def calculate_mar(
    top_center: Tuple[float, ...],
    bottom_center: Tuple[float, ...],
    top_left: Tuple[float, ...],
    bottom_left: Tuple[float, ...],
    top_right: Tuple[float, ...],
    bottom_right: Tuple[float, ...],
    left_corner: Tuple[float, ...],
    right_corner: Tuple[float, ...]
) -> float:
    """
    Computes Mouth Aspect Ratio (MAR) using 3 vertical distances and 1 horizontal width.
    
    Formula:
        MAR = (||v1|| + ||v2|| + ||v3||) / (2.0 * ||h||)
    """
    d_v1 = euclidean_distance(top_center, bottom_center)
    d_v2 = euclidean_distance(top_left, bottom_left)
    d_v3 = euclidean_distance(top_right, bottom_right)
    d_h = euclidean_distance(left_corner, right_corner)

    if d_h <= 1e-6:
        return 0.0

    mar = (d_v1 + d_v2 + d_v3) / (2.0 * d_h)
    return float(mar)


def compute_mouth_metrics(
    landmarks: Union[List[Any], np.ndarray],
    yawn_threshold: float = 0.65,
    open_threshold: float = 0.35
) -> Dict[str, Union[float, MouthState]]:
    """
    Computes Mouth Aspect Ratio (MAR) and categorical mouth state from facial landmarks.
    """
    if landmarks is None or len(landmarks) < 468:
        return {
            "mar": 0.0,
            "state": MouthState.UNKNOWN
        }

    def get_pt(idx: int):
        pt = landmarks[idx]
        if hasattr(pt, 'x') and hasattr(pt, 'y'):
            z = getattr(pt, 'z', 0.0)
            return (pt.x, pt.y, z)
        return (pt[0], pt[1], pt[2] if len(pt) > 2 else 0.0)

    mar = calculate_mar(
        top_center=get_pt(MOUTH_TOP_CENTER),
        bottom_center=get_pt(MOUTH_BOTTOM_CENTER),
        top_left=get_pt(MOUTH_TOP_LEFT),
        bottom_left=get_pt(MOUTH_BOTTOM_LEFT),
        top_right=get_pt(MOUTH_TOP_RIGHT),
        bottom_right=get_pt(MOUTH_BOTTOM_RIGHT),
        left_corner=get_pt(MOUTH_LEFT_CORNER),
        right_corner=get_pt(MOUTH_RIGHT_CORNER),
    )

    if mar >= yawn_threshold:
        state = MouthState.YAWN
    elif mar >= open_threshold:
        state = MouthState.OPEN
    else:
        state = MouthState.CLOSED

    return {
        "mar": round(mar, 4),
        "state": state
    }
