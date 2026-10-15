"""Head pose and orientation estimation (Pitch, Yaw, Roll) via Perspective-n-Point (PnP)."""

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np


# 3D canonical facial model reference coordinates (in mm, approx. standard human face)
# 1: Nose tip, 152: Chin, 33: Left eye outer, 263: Right eye outer, 61: Left mouth corner, 291: Right mouth corner
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (idx 1)
    (0.0, -330.0, -65.0),        # Chin (idx 152)
    (-225.0, 170.0, -135.0),     # Left eye outer corner (idx 33)
    (225.0, 170.0, -135.0),      # Right eye outer corner (idx 263)
    (-150.0, -150.0, -125.0),    # Left mouth corner (idx 61)
    (150.0, -150.0, -125.0)      # Right mouth corner (idx 291)
], dtype=np.float64)

LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


def estimate_head_pose(
    landmarks: Union[List[Any], np.ndarray],
    image_shape: Tuple[int, int]
) -> Dict[str, float]:
    """
    Estimates 3D head pose angles (pitch, yaw, roll in degrees) using cv2.solvePnP.
    
    Args:
        landmarks: List of landmarks (with .x, .y, .z normalized coordinates).
        image_shape: (height, width) of the image frame.
        
    Returns:
        Dict with 'pitch', 'yaw', 'roll' in degrees, and 'is_nodding' boolean indicator.
    """
    h, w = image_shape[:2]
    if landmarks is None or len(landmarks) < 468 or h <= 0 or w <= 0:
        return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0, "is_nodding": False}

    image_points = []
    for idx in LANDMARK_INDICES:
        pt = landmarks[idx]
        if hasattr(pt, 'x') and hasattr(pt, 'y'):
            px, py = pt.x * w, pt.y * h
        else:
            px, py = pt[0] * w, pt[1] * h
        image_points.append([px, py])

    image_points = np.array(image_points, dtype=np.float64)

    # Approximate camera matrix assuming principal point at center and focal length ~ width
    focal_length = w
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0, "is_nodding": False}

    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)

    # Decompose rotation matrix into Euler angles
    # Note: Projection angles in degrees
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    singular = sy < 1e-6

    if not singular:
        x_angle = math.atan2(rmat[2, 1], rmat[2, 2])
        y_angle = math.atan2(-rmat[2, 0], sy)
        z_angle = math.atan2(rmat[1, 0], rmat[0, 0])
    else:
        x_angle = math.atan2(-rmat[1, 2], rmat[1, 1])
        y_angle = math.atan2(-rmat[2, 0], sy)
        z_angle = 0.0

    pitch = math.degrees(x_angle)
    yaw = math.degrees(y_angle)
    roll = math.degrees(z_angle)

    # In standard face orientation, head nodding forward corresponds to negative pitch
    is_nodding = pitch < -18.0

    return {
        "pitch": round(pitch, 2),
        "yaw": round(yaw, 2),
        "roll": round(roll, 2),
        "is_nodding": is_nodding
    }
