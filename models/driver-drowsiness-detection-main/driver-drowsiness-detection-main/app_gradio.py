"""Gradio UI for Driver Drowsiness Detection — free on Hugging Face Spaces.

Layout mirrors the local Streamlit app:
  [Controls sidebar | Large processed video | Metrics panel]

Run locally:  python app_gradio.py
Deploy:       Push to a HF Space with SDK: gradio, app_file: app_gradio.py
"""
import time

import cv2
import dlib
import gradio as gr
import numpy as np

from src import DetectorConfig, DrowsinessDetector, LandmarkExtractor
from src.paths import SHAPE_PREDICTOR

# On HF Spaces the `spaces` package is auto-installed; locally it may be absent.
try:
    import spaces as _spaces
    _gpu = _spaces.GPU
except Exception:
    def _gpu(fn):
        return fn

_extractor = None


def get_extractor():
    global _extractor
    if _extractor is None:
        _extractor = LandmarkExtractor(
            detector=dlib.get_frontal_face_detector(),
            predictor=dlib.shape_predictor(SHAPE_PREDICTOR),
        )
    return _extractor


# Okabe-Ito colorblind-safe palette (RGB — Gradio receives RGB frames)
_STATUS_RGB = {
    "awake":   (0,   114, 178),
    "fatigue": (230, 159,   0),
    "drowsy":  (213,  94,   0),
    "no_face": (139, 148, 158),
}
_STATUS_BADGE = {
    "awake":   ("✅ AWAKE",   "#0072b2", "#fff"),
    "fatigue": ("😴 FATIGUE", "#e69f00", "#111"),
    "drowsy":  ("⚠️ DROWSY",  "#d55e00", "#fff"),
    "no_face": ("👤 NO FACE", "#8b949e", "#111"),
}

# ── CSS: dark theme matching Streamlit ────────────────────────────────────────
_CSS = """
body, .gradio-container { background:#0e1117 !important; color:#fafafa; }
footer { display:none !important; }
.dark { --body-background-fill:#0e1117; }
.block { background:#0e1117 !important; }
label.svelte-1b6s6s { color:#fafafa !important; }
.metric-grid { display:grid; grid-template-columns:1fr 1fr; gap:0.5rem; margin-top:0.5rem; }
.metric-card {
    background:#1e2530; border-radius:0.5rem; padding:0.65rem 0.9rem;
}
.metric-label { font-size:0.72rem; color:#9ca3af; margin-bottom:0.1rem; font-family:sans-serif; }
.metric-value { font-size:2.0rem; font-weight:700; color:#fafafa; line-height:1.1; font-family:sans-serif; }
"""


def _status_html(label, bg, fg):
    return (
        f'<div style="padding:0.75rem 1rem;border-radius:0.6rem;text-align:center;'
        f'font-size:1.55rem;font-weight:700;letter-spacing:0.5px;color:{fg};background:{bg};">'
        f'{label}</div>'
    )


def _metrics_html(ear, mar, head, perclos, yawns, episodes, fps):
    def card(label, value):
        return (
            f'<div class="metric-card">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>'
        )

    return (
        f'<div style="color:#fafafa;font-family:sans-serif;">'
        f'<div class="metric-grid">'
        f'{card("EAR", ear)}'
        f'{card("MAR", mar)}'
        f'{card("Head drop", head)}'
        f'{card("PERCLOS", perclos)}'
        f'{card("Yawns", yawns)}'
        f'{card("Episodes", episodes)}'
        f'</div>'
        f'<div style="margin-top:0.5rem;">{card("FPS", fps)}</div>'
        f'</div>'
    )


_IDLE_BADGE   = _status_html("⏸ IDLE", "#57606a", "#fff")
_IDLE_METRICS = _metrics_html("—", "—", "—", "—", 0, 0, "0.0")


@_gpu
def process(
    frame, detector, fps_state,
    ear_thresh, alarm_seconds,
    yawn_on, mar_thresh, yawn_seconds,
    nod_on, nod_sensitivity, nod_seconds,
    perclos_on, perclos_window, perclos_thresh,
):
    """Process one webcam frame; called by Gradio's .stream() every ~100 ms."""
    if frame is None:
        return None, detector, fps_state, _IDLE_BADGE, _IDLE_METRICS

    if detector is None:
        detector = DrowsinessDetector(extractor=get_extractor())

    detector.config = DetectorConfig(
        ear_thresh=ear_thresh,
        alarm_seconds=alarm_seconds,
        yawn_enabled=yawn_on,
        mar_thresh=mar_thresh,
        yawn_seconds=yawn_seconds,
        nod_enabled=nod_on,
        nod_sensitivity=nod_sensitivity / 100.0,
        nod_seconds=nod_seconds,
        perclos_enabled=perclos_on,
        perclos_window=int(perclos_window),
        perclos_thresh=perclos_thresh / 100.0,
    )

    # FPS
    now = time.time()
    dt  = now - fps_state.get("t", now)
    fps_val = 1.0 / dt if dt > 0.001 else fps_state.get("fps", 0.0)
    fps_val = 0.9 * fps_state.get("fps", fps_val) + 0.1 * fps_val   # smoothed
    fps_state = {"t": now, "fps": fps_val}

    img  = cv2.flip(frame.copy(), 1)                  # mirror to match webcam view
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    res  = detector.process(gray, now)

    # ── Landmark overlays ───────────────────────────────────────────────────
    if res.face_found:
        cv2.drawContours(img, [cv2.convexHull(res.left_eye)],  -1, (0, 255, 0), 1)
        cv2.drawContours(img, [cv2.convexHull(res.right_eye)], -1, (0, 255, 0), 1)
        cv2.drawContours(img, [cv2.convexHull(res.mouth)],     -1, (255, 140, 0), 1)
        h_img = img.shape[0]
        cv2.putText(img,
                    f"EAR {res.ear:.2f}  MAR {res.mar:.2f}  PERCLOS {res.perclos*100:.0f}%",
                    (10, h_img - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    # Status label on frame
    col = _STATUS_RGB.get(res.status, (87, 96, 106))
    cv2.putText(img, res.status.upper().replace("_", " "),
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)

    h, w = img.shape[:2]

    # Fatigue border
    if res.status == "fatigue":
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (230, 159, 0), 5)

    # Alarm overlay (flashing, escalates with alarm_level)
    if res.alarm:
        flash_hz = 2 + res.alarm_level
        if int(time.time() * flash_hz) % 2 == 0:
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (213, 94, 0), -1)
            alpha = 0.22 + 0.08 * (res.alarm_level - 1)
            cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (213, 94, 0), 6 + 3 * res.alarm_level)
        bang = "!" * res.alarm_level
        cv2.putText(img, f"WAKE UP{bang}",
                    (int(w * 0.08), int(h * 0.50)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        cv2.putText(img, f"({res.alarm_reason})",
                    (int(w * 0.08), int(h * 0.50) + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 200), 2)

    # ── Status badge ────────────────────────────────────────────────────────
    label, bg, fg = _STATUS_BADGE.get(res.status, ("⏸ IDLE", "#57606a", "#fff"))
    badge_html = _status_html(label, bg, fg)

    # ── Metric values ───────────────────────────────────────────────────────
    ear_str  = f"{res.ear:.3f}"                                    if res.ear  is not None else "—"
    mar_str  = f"{res.mar:.3f}"                                    if res.mar  is not None else "—"
    head_str = f"{res.head_drop_pct * 100:.0f}%"                   if res.face_found and nod_on else "—"
    perc_str = f"{res.perclos * 100:.0f}%"

    metrics_html = _metrics_html(
        ear_str, mar_str, head_str, perc_str,
        res.yawns, res.episodes, f"{fps_val:.1f}",
    )

    return img, detector, fps_state, badge_html, metrics_html


# ── Build UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(title="Driver Drowsiness Detection", css=_CSS,
               theme=gr.themes.Base(
                   primary_hue=gr.themes.colors.blue,
                   neutral_hue=gr.themes.colors.slate,
               )) as demo:

    detector_state = gr.State(None)
    fps_state      = gr.State({"t": 0.0, "fps": 0.0})

    gr.Markdown("""# 🚗 Driver Drowsiness Detection
Multi-signal fatigue monitoring: eye closure · yawning · head-nod · PERCLOS.""")

    with gr.Row():
        # ── Column 1: Controls sidebar ───────────────────────────────────────
        with gr.Column(scale=1, min_width=260):
            gr.Markdown("### 📷 Camera")
            webcam_in = gr.Image(
                sources=["webcam"], streaming=True, type="numpy",
                label="Camera — click ▶ to start",
            )

            gr.Markdown("### ⚙️ Controls")
            gr.Markdown("**Eye closure**")
            ear_thresh    = gr.Slider(0.10, 0.40, 0.25, step=0.01, label="Eye-closed threshold (EAR)")
            alarm_seconds = gr.Slider(0.5,  5.0,  1.5,  step=0.1,  label="Alarm after eyes closed (s)")

            with gr.Accordion("😮 Yawn detection", open=True):
                yawn_on      = gr.Checkbox(value=True,  label="Enable")
                mar_thresh   = gr.Slider(0.3, 1.0, 0.60, step=0.05, label="Mouth-open threshold (MAR)")
                yawn_seconds = gr.Slider(0.5, 3.0, 1.2,  step=0.1,  label="Count yawn after (s)")

            with gr.Accordion("🙇 Head-nod detection", open=True):
                nod_on          = gr.Checkbox(value=True, label="Enable")
                nod_sensitivity = gr.Slider(5, 40, 18, step=1,   label="Head-drop sensitivity (%)")
                nod_seconds     = gr.Slider(0.5, 3.0, 1.2, step=0.1, label="Alarm after head down (s)")

            with gr.Accordion("📉 PERCLOS", open=True):
                perclos_on     = gr.Checkbox(value=True, label="Enable")
                perclos_window = gr.Slider(10, 120, 30, step=5, label="Window (s)")
                perclos_thresh = gr.Slider(5,  50,  20, step=1, label="Fatigue threshold (%)")

        # ── Column 2: Main video (large) ─────────────────────────────────────
        with gr.Column(scale=3):
            webcam_out = gr.Image(type="numpy", label="🔍 Live Feed")

        # ── Column 3: Status + metrics ───────────────────────────────────────
        with gr.Column(scale=1, min_width=200):
            status_badge = gr.HTML(_IDLE_BADGE)
            metrics_disp = gr.HTML(_IDLE_METRICS)

    gr.Markdown("""---
**Tip:** Sit upright for the first few seconds so the head-nod baseline calibrates.
Lower the EAR threshold if alarms are too slow; raise it to reduce false alarms.
⚠️ *Demo / educational project — not a certified safety device.*""")

    _controls = [
        ear_thresh, alarm_seconds,
        yawn_on, mar_thresh, yawn_seconds,
        nod_on, nod_sensitivity, nod_seconds,
        perclos_on, perclos_window, perclos_thresh,
    ]

    webcam_in.stream(
        fn=process,
        inputs=[webcam_in, detector_state, fps_state] + _controls,
        outputs=[webcam_out, detector_state, fps_state, status_badge, metrics_disp],
        stream_every=0.1,
        time_limit=None,
    )


if __name__ == "__main__":
    demo.launch()
