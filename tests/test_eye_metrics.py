"""Unit tests for Eye Aspect Ratio (EAR) and eye state classification."""

import pytest
import numpy as np
from src.vision.eye_metrics import (
    calculate_ear,
    compute_eye_metrics,
    euclidean_distance,
    EyeState,
    LEFT_EYE_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
)


def test_euclidean_distance_2d():
    p1 = (0.0, 0.0)
    p2 = (3.0, 4.0)
    assert euclidean_distance(p1, p2) == pytest.approx(5.0)


def test_euclidean_distance_3d():
    p1 = (0.0, 0.0, 0.0)
    p2 = (1.0, 2.0, 2.0)
    assert euclidean_distance(p1, p2) == pytest.approx(3.0)


def test_calculate_ear_open_eye():
    # Synthetic eye points with wide vertical opening
    # p1=(0, 0), p4=(10, 0) -> width = 10
    # p2=(3, 3), p6=(3, -3) -> v1 = 6
    # p3=(7, 3), p5=(7, -3) -> v2 = 6
    # EAR = (6 + 6) / (2 * 10) = 12 / 20 = 0.60
    eye_points = [
        (0.0, 0.0),
        (3.0, 3.0),
        (7.0, 3.0),
        (10.0, 0.0),
        (7.0, -3.0),
        (3.0, -3.0),
    ]
    ear = calculate_ear(eye_points)
    assert ear == pytest.approx(0.60)


def test_calculate_ear_closed_eye():
    # Synthetic closed eye points: vertical distances near zero
    eye_points = [
        (0.0, 0.0),
        (3.0, 0.1),
        (7.0, 0.1),
        (10.0, 0.0),
        (7.0, -0.1),
        (3.0, -0.1),
    ]
    # EAR = (0.2 + 0.2) / 20 = 0.02
    ear = calculate_ear(eye_points)
    assert ear == pytest.approx(0.02)


def test_calculate_ear_zero_width():
    # Degenerate eye with zero width
    eye_points = [(0.0, 0.0)] * 6
    ear = calculate_ear(eye_points)
    assert ear == 0.0


def test_calculate_ear_insufficient_points():
    eye_points = [(0.0, 0.0)] * 4
    ear = calculate_ear(eye_points)
    assert ear == 0.0


def test_compute_eye_metrics_states():
    # Create 478 mock landmarks
    mock_landmarks = [(0.5, 0.5, 0.0)] * 478

    # Set up open eyes
    # Left eye: [362, 385, 387, 263, 373, 380]
    mock_landmarks[362] = (0.30, 0.50, 0.0)
    mock_landmarks[263] = (0.40, 0.50, 0.0) # width 0.10
    mock_landmarks[385] = (0.33, 0.53, 0.0)
    mock_landmarks[380] = (0.33, 0.47, 0.0) # v1 0.06
    mock_landmarks[387] = (0.37, 0.53, 0.0)
    mock_landmarks[373] = (0.37, 0.47, 0.0) # v2 0.06

    # Right eye: [33, 160, 158, 133, 153, 144]
    mock_landmarks[33] = (0.60, 0.50, 0.0)
    mock_landmarks[133] = (0.70, 0.50, 0.0) # width 0.10
    mock_landmarks[160] = (0.63, 0.53, 0.0)
    mock_landmarks[144] = (0.63, 0.47, 0.0) # v1 0.06
    mock_landmarks[158] = (0.67, 0.53, 0.0)
    mock_landmarks[153] = (0.67, 0.47, 0.0) # v2 0.06

    metrics = compute_eye_metrics(mock_landmarks, closed_threshold=0.22, partial_threshold=0.26)
    assert metrics["combined_ear"] > 0.40
    assert metrics["state"] == EyeState.OPEN

    # Now close eyes
    mock_landmarks[385] = (0.33, 0.505, 0.0)
    mock_landmarks[380] = (0.33, 0.495, 0.0) # v1 = 0.01
    mock_landmarks[387] = (0.37, 0.505, 0.0)
    mock_landmarks[373] = (0.37, 0.495, 0.0) # v2 = 0.01
    mock_landmarks[160] = (0.63, 0.505, 0.0)
    mock_landmarks[144] = (0.63, 0.495, 0.0)
    mock_landmarks[158] = (0.67, 0.505, 0.0)
    mock_landmarks[153] = (0.67, 0.495, 0.0)

    closed_metrics = compute_eye_metrics(mock_landmarks, closed_threshold=0.22)
    assert closed_metrics["combined_ear"] < 0.22
    assert closed_metrics["state"] == EyeState.CLOSED
