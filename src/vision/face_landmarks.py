"""MediaPipe Tasks Vision FaceLandmarker wrapper for geometry and blendshape extraction."""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from src.utils.logging_config import setup_logger

logger = setup_logger("FaceLandmarker")


class FaceLandmarkerWrapper:
    """Wrapper around MediaPipe Tasks Vision FaceLandmarker."""

    def __init__(
        self,
        model_path: str = "models/face_landmarker.task",
        num_faces: int = 1,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: str = "IMAGE"
    ):
        self.model_path = model_path
        self.num_faces = num_faces
        self.min_detection_conf = min_face_detection_confidence
        self.min_presence_conf = min_face_presence_confidence
        self.min_tracking_conf = min_tracking_confidence
        self.running_mode_str = running_mode.upper()

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"MediaPipe Face Landmarker model asset not found at '{self.model_path}'."
            )

        self._init_detector()

    def _init_detector(self) -> None:
        """Initializes the MediaPipe FaceLandmarker instance."""
        base_options = python.BaseOptions(
            model_asset_path=self.model_path,
            delegate=python.BaseOptions.Delegate.CPU,
        )
        
        mode = vision.RunningMode.IMAGE
        if self.running_mode_str == "VIDEO":
            mode = vision.RunningMode.VIDEO

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=self.num_faces,
            min_face_detection_confidence=self.min_detection_conf,
            min_face_presence_confidence=self.min_presence_conf,
            min_tracking_confidence=self.min_tracking_conf,
            running_mode=mode
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        logger.info(f"Initialized MediaPipe FaceLandmarker with '{self.model_path}' in {self.running_mode_str} mode.")

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Processes a BGR image frame and extracts primary face data.
        
        Returns:
            Dict containing:
                'landmarks': List of normalized landmark objects
                'blendshapes': Dict[str, float] with 52 blendshape scores
                'bbox': (x, y, w, h) in pixel coordinates
                'confidence': float
            Or None if no face is detected.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.running_mode_str == "VIDEO" and timestamp_ms is not None:
            detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)
        else:
            detection_result = self.detector.detect(mp_image)

        if not detection_result.face_landmarks or len(detection_result.face_landmarks) == 0:
            return None

        # Filter for primary face: select face with largest bounding box area
        primary_idx = 0
        max_area = 0.0

        for i, face_lms in enumerate(detection_result.face_landmarks):
            xs = [lm.x for lm in face_lms]
            ys = [lm.y for lm in face_lms]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if area > max_area:
                max_area = area
                primary_idx = i

        landmarks = detection_result.face_landmarks[primary_idx]

        # Calculate pixel bounding box
        xs = [int(lm.x * w) for lm in landmarks]
        ys = [int(lm.y * h) for lm in landmarks]
        x_min, x_max = max(0, min(xs)), min(w, max(xs))
        y_min, y_max = max(0, min(ys)), min(h, max(ys))
        bbox = (x_min, y_min, max(0, x_max - x_min), max(0, y_max - y_min))

        # Extract blendshapes dictionary
        blendshapes_dict: Dict[str, float] = {}
        if detection_result.face_blendshapes and len(detection_result.face_blendshapes) > primary_idx:
            categories = detection_result.face_blendshapes[primary_idx]
            for cat in categories:
                blendshapes_dict[cat.category_name] = float(cat.score)

        return {
            "landmarks": landmarks,
            "blendshapes": blendshapes_dict,
            "bbox": bbox,
            "confidence": 1.0  # Detection was positive and filtered
        }

    def draw_landmarks(
        self,
        frame_bgr: np.ndarray,
        landmarks: List[Any],
        draw_mesh: bool = False
    ) -> np.ndarray:
        """Draws bounding box or facial landmark dots onto the BGR frame."""
        h, w = frame_bgr.shape[:2]
        out_frame = frame_bgr.copy()

        # Key points to visualize: eyes, lips, nose
        key_indices = [33, 133, 362, 263, 1, 61, 291, 13, 14, 152]
        
        if draw_mesh:
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(out_frame, (cx, cy), 1, (0, 220, 255), -1)
        else:
            for idx in key_indices:
                if idx < len(landmarks):
                    lm = landmarks[idx]
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(out_frame, (cx, cy), 2, (0, 255, 128), -1)

        return out_frame

    def close(self) -> None:
        """Releases the underlying detector resources."""
        if hasattr(self, 'detector') and self.detector is not None:
            self.detector.close()
            self.detector = None
