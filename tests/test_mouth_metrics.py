"""Unit tests for Mouth Aspect Ratio (MAR) and mouth state classification."""

import pytest
from src.vision.mouth_metrics import (
    calculate_mar,
    compute_mouth_metrics,
    MouthState,
    MOUTH_LEFT_CORNER,
    MOUTH_RIGHT_CORNER,
    MOUTH_TOP_CENTER,
    MOUTH_BOTTOM_CENTER,
    MOUTH_TOP_LEFT,
    MOUTH_BOTTOM_LEFT,
    MOUTH_TOP_RIGHT,
    MOUTH_BOTTOM_RIGHT,
)


def test_calculate_mar_open():
    # Width = 10, each vertical pair distance = 6
    # MAR = (6 + 6 + 6) / (2 * 10) = 18 / 20 = 0.90
    mar = calculate_mar(
        top_center=(5.0, 3.0),
        bottom_center=(5.0, -3.0),
        top_left=(2.0, 3.0),
        bottom_left=(2.0, -3.0),
        top_right=(8.0, 3.0),
        bottom_right=(8.0, -3.0),
        left_corner=(0.0, 0.0),
        right_corner=(10.0, 0.0),
    )
    assert mar == pytest.approx(0.90)


def test_calculate_mar_closed():
    # Width = 10, vertical distances = 0.2
    # MAR = (0.2 + 0.2 + 0.2) / 20 = 0.6 / 20 = 0.03
    mar = calculate_mar(
        top_center=(5.0, 0.1),
        bottom_center=(5.0, -0.1),
        top_left=(2.0, 0.1),
        bottom_left=(2.0, -0.1),
        top_right=(8.0, 0.1),
        bottom_right=(8.0, -0.1),
        left_corner=(0.0, 0.0),
        right_corner=(10.0, 0.0),
    )
    assert mar == pytest.approx(0.03)


def test_compute_mouth_metrics_states():
    mock_landmarks = [(0.5, 0.5, 0.0)] * 478

    # Set up normal closed mouth
    mock_landmarks[MOUTH_LEFT_CORNER] = (0.40, 0.70, 0.0)
    mock_landmarks[MOUTH_RIGHT_CORNER] = (0.60, 0.70, 0.0)
    mock_landmarks[MOUTH_TOP_CENTER] = (0.50, 0.69, 0.0)
    mock_landmarks[MOUTH_BOTTOM_CENTER] = (0.50, 0.71, 0.0)
    mock_landmarks[MOUTH_TOP_LEFT] = (0.45, 0.69, 0.0)
    mock_landmarks[MOUTH_BOTTOM_LEFT] = (0.45, 0.71, 0.0)
    mock_landmarks[MOUTH_TOP_RIGHT] = (0.55, 0.69, 0.0)
    mock_landmarks[MOUTH_BOTTOM_RIGHT] = (0.55, 0.71, 0.0)

    closed_res = compute_mouth_metrics(mock_landmarks, yawn_threshold=0.65, open_threshold=0.35)
    assert closed_res["state"] == MouthState.CLOSED

    # Set up yawn wide mouth
    mock_landmarks[MOUTH_TOP_CENTER] = (0.50, 0.60, 0.0)
    mock_landmarks[MOUTH_BOTTOM_CENTER] = (0.50, 0.80, 0.0)
    mock_landmarks[MOUTH_TOP_LEFT] = (0.45, 0.62, 0.0)
    mock_landmarks[MOUTH_BOTTOM_LEFT] = (0.45, 0.78, 0.0)
    mock_landmarks[MOUTH_TOP_RIGHT] = (0.55, 0.62, 0.0)
    mock_landmarks[MOUTH_BOTTOM_RIGHT] = (0.55, 0.78, 0.0)

    yawn_res = compute_mouth_metrics(mock_landmarks, yawn_threshold=0.65, open_threshold=0.35)
    assert yawn_res["mar"] > 0.65
    assert yawn_res["state"] == MouthState.YAWN
