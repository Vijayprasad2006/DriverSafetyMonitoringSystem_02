"""YOLO-based drowsiness detector — press 'q' to quit.

Uses the trained model in models/last.pt. Shares paths + the non-stuttering
AlarmPlayer with the rest of the project; alarms when a closed eye is seen for
a sustained period (time-based, so it behaves the same across frame rates).
"""
import os
import sys
import time

import cv2
from ultralytics import YOLO

# Make the project root importable when run as `python detection/detection.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import AlarmPlayer          # noqa: E402
from src.paths import YOLO_MODEL     # noqa: E402
from src.colors import BGR          # noqa: E402

CLOSED_ALARM_SECONDS = 1.0           # eyes closed this long -> alarm
CONF = 0.5


def main(cam_index=0):
    model = YOLO(YOLO_MODEL)
    alarm = AlarmPlayer()
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Could not open camera {cam_index}.")
        return

    closed_since = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(frame, imgsz=640, conf=CONF, verbose=False)
            eye_closed = False

            for r in results:
                for box, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                    label = model.names[int(cls)]
                    x1, y1, x2, y2 = box.astype(int)
                    if label in ("close", "closed_eye"):
                        eye_closed = True
                        cv2.rectangle(frame, (x1, y1), (x2, y2), BGR["drowsy"], 2)
                        cv2.putText(frame, "Closed", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, BGR["drowsy"], 2)
                    elif label in ("open", "open_eye"):
                        cv2.rectangle(frame, (x1, y1), (x2, y2), BGR["awake"], 2)
                        cv2.putText(frame, "Open", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, BGR["awake"], 2)

            now = time.time()
            if eye_closed:
                closed_since = closed_since or now
            else:
                closed_since = None

            if closed_since and now - closed_since >= CLOSED_ALARM_SECONDS:
                cv2.putText(frame, "ALERT! Drowsiness Detected", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, BGR["drowsy"], 3)
                alarm.play()
            else:
                alarm.stop()

            cv2.imshow("Drowsiness Detection - YOLO (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        alarm.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
