"""Unit tests for browser webcam data-URL decoding."""

import base64
import cv2
import numpy as np

from src.camera.browser_webcam import decode_data_url_to_bgr


def test_decode_valid_jpeg_data_url():
    img = np.full((24, 32, 3), (10, 200, 30), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    decoded = decode_data_url_to_bgr(f"data:image/jpeg;base64,{b64}")
    assert decoded is not None
    assert decoded.shape == (24, 32, 3)


def test_decode_invalid_data_url_returns_none():
    assert decode_data_url_to_bgr(None) is None
    assert decode_data_url_to_bgr("") is None
    assert decode_data_url_to_bgr("not-a-data-url") is None
    assert decode_data_url_to_bgr("data:image/jpeg;base64,!!!invalid!!!") is None
