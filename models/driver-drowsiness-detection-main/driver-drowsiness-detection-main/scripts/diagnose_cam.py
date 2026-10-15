"""Diagnose why no face is detected: report brightness, try dlib HOG + an
OpenCV Haar cascade, and save one frame for inspection."""
import json
import os
import sys

import cv2
import dlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.paths import SHAPE_PREDICTOR  # noqa

OUT = os.path.join(os.environ.get("TEMP", "."), "cam_frame.jpg")


def main(cam=0, warmup=20):
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        print(json.dumps({"ok": False, "error": "cannot open camera"}))
        return
    frame = None
    for _ in range(warmup):
        ok, frame = cap.read()
    cap.release()
    if frame is None:
        print(json.dumps({"ok": False, "error": "no frame"}))
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hog = dlib.get_frontal_face_detector()
    hog_faces = len(hog(gray, 0))
    hog_up = len(hog(gray, 1))  # upsample once (finds smaller/farther faces)

    cv2.imwrite(OUT, frame)
    print(json.dumps({
        "ok": True,
        "shape": list(frame.shape),
        "brightness_mean": round(float(gray.mean()), 1),
        "brightness_min": int(gray.min()),
        "brightness_max": int(gray.max()),
        "dlib_hog_faces": hog_faces,
        "dlib_hog_upsampled_faces": hog_up,
        "saved_frame": OUT,
    }, indent=2))


if __name__ == "__main__":
    main()
