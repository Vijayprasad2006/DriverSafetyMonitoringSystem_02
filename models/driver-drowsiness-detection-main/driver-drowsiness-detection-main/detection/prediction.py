"""Desktop (OpenCV window) drowsiness detector — press 'q' to quit.

Thin client over the shared `src` library, so it gets the same multi-signal
logic (eye closure, yawning, head-nod, PERCLOS) as the Streamlit app.
"""
import os
import sys
import time

import cv2

# Make the project root importable when run as `python detection/prediction.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import DrowsinessDetector, AlarmPlayer  # noqa: E402
from src.colors import BGR  # noqa: E402

STATUS_COLORS = BGR  # colorblind-safe palette (see src/colors.py)


def main(cam_index=0, mirror=True):
    detector = DrowsinessDetector()
    alarm = AlarmPlayer()
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Could not open camera {cam_index}.")
        return

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), time.time())

            if res.face_found:
                cv2.drawContours(frame, [cv2.convexHull(res.left_eye)], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [cv2.convexHull(res.right_eye)], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [cv2.convexHull(res.mouth)], -1, (255, 180, 0), 1)

            color = STATUS_COLORS.get(res.status, (255, 255, 255))
            cv2.putText(frame, res.status.upper().replace("_", " "), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            if res.ear is not None:
                cv2.putText(frame, f"EAR {res.ear:.2f}  MAR {res.mar:.2f}  "
                            f"PERCLOS {res.perclos*100:.0f}%  Yawns {res.yawns}",
                            (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (200, 200, 200), 1)
            if res.alarm:
                bang = "!" * res.alarm_level
                cv2.putText(frame, f"ALERT{bang} {res.alarm_reason}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, BGR["drowsy"], 3)
                alarm.set_volume(min(1.0, 0.6 + 0.2 * (res.alarm_level - 1)))  # escalate
                alarm.play()
            else:
                alarm.stop()

            cv2.imshow("Drowsiness Detection (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        alarm.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
