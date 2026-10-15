"""Personal calibration helper — measures YOUR real EAR / MAR / head-drop from
the webcam so we can pick good DetectorConfig defaults.

Usage:
    python scripts/tune.py --seconds 4 --label open
    python scripts/tune.py --seconds 4 --label closed
    python scripts/tune.py --seconds 4 --label yawn

Prints JSON stats (median / p10 / p90) for whichever facial state you hold
during the capture. No display window — it just reads frames and measures.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import LandmarkExtractor
from src.geometry import eye_aspect_ratio, mouth_aspect_ratio, head_drop_ratio


def pct(vals, p):
    return float(np.percentile(vals, p)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--label", default="open")
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(json.dumps({"ok": False, "error": f"could not open camera {args.cam}"}))
        return

    ext = LandmarkExtractor()
    ears, mars, drops = [], [], []
    frames = faces = 0
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        shape = ext.extract(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if shape is None:
            continue
        faces += 1
        ears.append((eye_aspect_ratio(shape[36:42]) + eye_aspect_ratio(shape[42:48])) / 2.0)
        mars.append(mouth_aspect_ratio(shape))
        d = head_drop_ratio(shape)
        if d is not None:
            drops.append(d)
    cap.release()

    out = {
        "ok": True, "label": args.label, "frames": frames, "faces": faces,
        "face_rate": round(faces / frames, 2) if frames else 0,
        "ear":  {"median": pct(ears, 50),  "p10": pct(ears, 10),  "p90": pct(ears, 90)},
        "mar":  {"median": pct(mars, 50),  "p10": pct(mars, 10),  "p90": pct(mars, 90)},
        "drop": {"median": pct(drops, 50), "p10": pct(drops, 10), "p90": pct(drops, 90)},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
