"""Webcam capture and frame streaming abstraction using OpenCV."""

import time
from typing import Optional, Tuple, Union
import cv2
import numpy as np

from src.utils.logging_config import setup_logger

logger = setup_logger("Webcam")


class WebcamCapture:
    """Thread-safe OpenCV video capture wrapper with dynamic FPS tracking."""

    def __init__(
        self,
        device_index: Union[int, str] = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30
    ):
        self.device_index = device_index
        self.width = width
        self.height = height
        self.target_fps = target_fps

        self.cap: Optional[cv2.VideoCapture] = None
        self.is_opened: bool = False
        self._prev_frame_time: float = time.time()
        self.fps: float = 0.0

    def start(self) -> bool:
        """Initializes the camera capture device."""
        if self.is_opened and self.cap is not None:
            return True

        try:
            import platform
            if platform.system() == "Windows" and isinstance(self.device_index, int):
                self.cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.device_index)
            else:
                self.cap = cv2.VideoCapture(self.device_index)

            if not self.cap.isOpened():
                logger.error(f"Failed to open video source '{self.device_index}'.")
                self.is_opened = False
                return False

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.is_opened = True
            self._prev_frame_time = time.time()
            logger.info("Camera initialized successfully.")
            return True

        except Exception as e:
            logger.error(f"Exception initializing camera: {e}")
            self.is_opened = False
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads a frame and updates dynamic FPS."""
        if not self.is_opened or self.cap is None:
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None

        # Measure FPS
        now = time.time()
        dt = now - self._prev_frame_time
        if dt > 0:
            current_fps = 1.0 / dt
            # Exponential smoothing on FPS
            self.fps = 0.9 * self.fps + 0.1 * current_fps if self.fps > 0 else current_fps
        self._prev_frame_time = now

        return True, frame

    def release(self) -> None:
        """Releases the camera device."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as e:
                logger.warning(f"Error releasing camera: {e}")
            self.cap = None
        self.is_opened = False
        logger.info("Camera released.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
