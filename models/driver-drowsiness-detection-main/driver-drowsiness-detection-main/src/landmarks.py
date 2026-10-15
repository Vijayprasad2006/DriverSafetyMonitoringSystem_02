"""Thin wrapper around dlib's detector + 68-point shape predictor.

Optional `detect_scale < 1.0` runs the (expensive) HOG face detector on a
downscaled frame and then predicts the 68 landmarks at full resolution. This
cuts CPU noticeably on weaker machines with no change of model and no loss of
signals (EAR / MAR / head-nod all still come from the full 68 points).
"""
import cv2
import dlib
from imutils import face_utils

from .geometry import largest_face
from .paths import SHAPE_PREDICTOR


class LandmarkExtractor:
    def __init__(self, predictor_path=SHAPE_PREDICTOR, detector=None, predictor=None,
                 detect_scale=1.0):
        # Allow passing pre-loaded objects (e.g. Streamlit's cached resources)
        self.detector = detector or dlib.get_frontal_face_detector()
        self.predictor = predictor or dlib.shape_predictor(predictor_path)
        self.detect_scale = detect_scale

    def extract(self, gray):
        """Return the 68x2 landmark array for the largest face, or None."""
        s = self.detect_scale
        if s and s != 1.0:
            small = cv2.resize(gray, None, fx=s, fy=s)
            faces = self.detector(small, 0)
            if not faces:
                return None
            f = largest_face(faces)
            rect = dlib.rectangle(int(f.left() / s), int(f.top() / s),
                                  int(f.right() / s), int(f.bottom() / s))
            return face_utils.shape_to_np(self.predictor(gray, rect))

        faces = self.detector(gray, 0)
        if not faces:
            return None
        return face_utils.shape_to_np(self.predictor(gray, largest_face(faces)))
