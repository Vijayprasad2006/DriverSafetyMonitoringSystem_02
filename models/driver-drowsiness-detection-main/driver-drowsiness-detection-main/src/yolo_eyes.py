"""Optional YOLO eye-state detector, used for sensor fusion.

Loads the trained model (models/last.pt) and reports whether the eyes look
closed in a frame. Kept separate from the core detector so the core has no
ultralytics dependency. Degrades gracefully (`available == False`) if the
model or ultralytics can't be loaded.
"""
from .paths import YOLO_MODEL

_CLOSED = ("close", "closed_eye")
_OPEN = ("open", "open_eye")


class YoloEyeDetector:
    def __init__(self, model_path=YOLO_MODEL, conf=0.5):
        self.available = False
        self.error = None
        self.conf = conf
        self._model = None
        self.names = {}
        try:
            from ultralytics import YOLO
            self._model = YOLO(model_path)
            self.names = self._model.names
            self.available = True
        except Exception as exc:
            self.error = str(exc)

    def detect(self, frame_bgr):
        """Return (eyes_closed, boxes).

        eyes_closed is True/False, or None when no eyes are detected (or the
        model is unavailable). boxes is a list of ((x1,y1,x2,y2), label).
        """
        if not self.available:
            return None, []
        results = self._model.predict(frame_bgr, imgsz=640, conf=self.conf, verbose=False)
        n_close = n_open = 0
        boxes = []
        for r in results:
            for box, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                label = self.names[int(cls)]
                boxes.append((box.astype(int), label))
                if label in _CLOSED:
                    n_close += 1
                elif label in _OPEN:
                    n_open += 1
        if n_close + n_open == 0:
            return None, boxes
        # Closed only when closed eyes strictly outnumber open ones (a tie, e.g.
        # a wink, counts as open to avoid spurious alarms — the time-based
        # sustain window handles genuine closures).
        return n_close > n_open, boxes
