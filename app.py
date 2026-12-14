"""DriveGuard AI — Real-Time Drowsiness Detection, Facial Expression Recognition & Fatigue Monitoring Dashboard."""

import os
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.alerts.alert_manager import AlertManager, AlertSeverity
from src.analytics.event_logger import EventLogger
from src.analytics.session_metrics import SessionMetrics
from src.camera.browser_webcam import decode_data_url_to_bgr, get_browser_webcam_component
from src.camera.webcam import WebcamCapture
from src.detection.drowsiness_engine import DrowsinessEngine, FatigueState
from src.detection.temporal_smoothing import EmotionSmoother
from src.detection.yawn_detector import YawnDetector
from src.models.emotion_classifier import EmotionClassifier
from src.utils.logging_config import setup_logger
from src.vision.eye_metrics import compute_eye_metrics
from src.vision.face_landmarks import FaceLandmarkerWrapper
from src.vision.head_pose import estimate_head_pose
from src.vision.mouth_metrics import compute_mouth_metrics

logger = setup_logger("App")

_KEY_LANDMARK_INDICES = [33, 133, 362, 263, 1, 61, 291, 13, 14, 152]

# Page Configuration
st.set_page_config(
    page_title="DriveGuard AI — Fatigue & Expression Monitoring",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark Professional CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #1a1e24;
        border: 1px solid #2d333b;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .badge-alert {
        background-color: #1b4728;
        color: #57ab5a;
        padding: 6px 14px;
        border-radius: 16px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-warning {
        background-color: #593d0c;
        color: #e3b341;
        padding: 6px 14px;
        border-radius: 16px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-danger {
        background-color: #5a1e22;
        color: #f85149;
        padding: 6px 14px;
        border-radius: 16px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
        animation: pulse 1s infinite alternate;
    }
    .badge-nodata {
        background-color: #2b3036;
        color: #8b949e;
        padding: 6px 14px;
        border-radius: 16px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    @keyframes pulse {
        from { opacity: 0.8; }
        to { opacity: 1.0; transform: scale(1.02); }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading MediaPipe Face Landmarker...")
def get_face_landmarker() -> Optional[FaceLandmarkerWrapper]:
    """Caches FaceLandmarker instance across rerun sessions."""
    model_path = "models/face_landmarker.task"
    if not os.path.exists(model_path):
        st.error(f"MediaPipe model asset not found at '{model_path}'.")
        return None
    try:
        return FaceLandmarkerWrapper(model_path=model_path, running_mode="IMAGE")
    except Exception as e:
        st.error(f"Failed to initialize FaceLandmarker: {e}")
        return None


@st.cache_resource(show_spinner="Loading Pretrained Emotion Classifier...")
def get_emotion_classifier() -> Optional[EmotionClassifier]:
    """Caches EmotionClassifier instance across rerun sessions."""
    model_path = "models/sklearn_model.joblib"
    try:
        return EmotionClassifier(model_path=model_path, confidence_threshold=0.35)
    except Exception as e:
        st.error(f"Failed to load EmotionClassifier: {e}")
        return None


def _build_dashboard_layout() -> Dict[str, Any]:
    """Builds the main dashboard columns, KPI placeholders, and lower telemetry tabs."""
    banner_placeholder = st.empty()
    col_video, col_telemetry = st.columns([1.1, 1.0])

    with col_video:
        video_slot = st.container()
        video_placeholder = st.empty()

    with col_telemetry:
        st.subheader("📊 Live Telemetry")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            kpi_ear = st.empty()
            kpi_perclos = st.empty()
            kpi_blinks = st.empty()
        with m_col2:
            kpi_mar = st.empty()
            kpi_emotion = st.empty()
            kpi_yawns = st.empty()

        kpi_nod = st.empty()
        kpi_health = st.empty()

    st.markdown("---")
    tab_analytics, tab_events, tab_summary, tab_disclaimer = st.tabs([
        "📈 Real-Time Charts", "📝 Event History", "📋 Session Summary", "ℹ️ Ethics & Safety"
    ])

    with tab_analytics:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.caption("Rolling Eye Aspect Ratio (EAR)")
            chart_ear = st.empty()
        with chart_col2:
            st.caption("Rolling PERCLOS (% Eye Closure)")
            chart_perclos = st.empty()

    with tab_events:
        table_events = st.empty()

    with tab_summary:
        summary_placeholder = st.empty()

    with tab_disclaimer:
        st.info(
            "**Advisory Use Only**: DriveGuard AI provides situational alertness awareness and is not "
            "a substitute for attentive, responsible driving. It does not interface with vehicle control systems. "
            "Facial expression analysis measures observable muscle activations (MediaPipe blendshapes) and "
            "does not establish medical diagnoses, psychological stress, or true emotional states. "
            "All processing runs locally on-device without data transmission."
        )

    return {
        "banner": banner_placeholder,
        "video_slot": video_slot,
        "video": video_placeholder,
        "kpi_ear": kpi_ear,
        "kpi_perclos": kpi_perclos,
        "kpi_blinks": kpi_blinks,
        "kpi_mar": kpi_mar,
        "kpi_emotion": kpi_emotion,
        "kpi_yawns": kpi_yawns,
        "kpi_nod": kpi_nod,
        "kpi_health": kpi_health,
        "chart_ear": chart_ear,
        "chart_perclos": chart_perclos,
        "table_events": table_events,
        "summary": summary_placeholder,
    }


def _process_frame(
    frame: np.ndarray,
    t_frame_start: float,
    fps_display: Optional[float],
    landmarker: FaceLandmarkerWrapper,
    emotion_clf: EmotionClassifier,
    ear_threshold: float,
    mar_threshold: float,
    draw_headpose_overlay: bool,
    draw_bbox_overlay: bool,
    draw_landmarks_overlay: bool,
    render_frame_overlays: bool,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Runs inference, updates fatigue/yawn/alert engines, and returns (frame, overlay_json, telemetry)."""
    face_data = landmarker.process_frame(frame)
    is_face_valid = face_data is not None

    ear_val = 0.0
    mar_val = 0.0
    pitch_val = 0.0
    is_nodding = False
    emotion_label = "None"
    emotion_conf = 0.0

    fh, fw = frame.shape[:2]
    overlay_json: Dict[str, Any] = {"frame_w": int(fw), "frame_h": int(fh)}

    if is_face_valid:
        landmarks = face_data["landmarks"]
        blendshapes = face_data["blendshapes"]
        bbox = face_data["bbox"]

        eye_res = compute_eye_metrics(landmarks, closed_threshold=ear_threshold)
        ear_val = float(eye_res["combined_ear"])

        mouth_res = compute_mouth_metrics(landmarks, yawn_threshold=mar_threshold)
        mar_val = float(mouth_res["mar"])

        if draw_headpose_overlay:
            pose_res = estimate_head_pose(landmarks, (fh, fw))
            pitch_val = pose_res["pitch"]
            is_nodding = pose_res["is_nodding"]

        raw_pred = emotion_clf.predict(blendshapes)
        smoothed_emotion_res = st.session_state.emotion_smoother.update(
            raw_pred["raw_emotion"], raw_pred["probabilities"]
        )
        emotion_label = smoothed_emotion_res["smoothed_emotion"]
        emotion_conf = smoothed_emotion_res["confidence"]

        if draw_bbox_overlay and bbox:
            overlay_json["bbox"] = [int(v) for v in bbox]
        if draw_landmarks_overlay:
            pts = []
            for idx in _KEY_LANDMARK_INDICES:
                if idx < len(landmarks):
                    lm = landmarks[idx]
                    pts.append([int(lm.x * fw), int(lm.y * fh)])
            overlay_json["landmarks"] = pts

        overlay_json["hud_top"] = f"EAR: {ear_val:.2f} | MAR: {mar_val:.2f}"
        overlay_json["hud_sub"] = f"Expression: {emotion_label} ({emotion_conf*100:.0f}%)"

        if render_frame_overlays:
            if draw_bbox_overlay and bbox:
                bx, by, bw, bh = bbox
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 128), 2)
            if draw_landmarks_overlay:
                frame = landmarker.draw_landmarks(frame, landmarks, draw_mesh=False)
            cv2.putText(
                frame, overlay_json["hud_top"],
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
            cv2.putText(
                frame, overlay_json["hud_sub"],
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2
            )

    yawn_res = st.session_state.yawn_detector.update(mar_val, timestamp=t_frame_start)
    if yawn_res["new_yawn_event"]:
        st.session_state.event_logger.log_event(
            "YAWN_DETECTED", "WARNING", f"Yawn #{yawn_res['total_yawns']}",
            value=yawn_res["current_yawn_duration"], timestamp=t_frame_start
        )

    drowsy_res = st.session_state.drowsiness_engine.update(
        ear=ear_val,
        is_face_valid=is_face_valid,
        timestamp=t_frame_start,
        is_nodding=is_nodding,
        yawn_active=yawn_res["is_yawning"]
    )

    fatigue_state = drowsy_res["state"]
    perclos = drowsy_res["perclos"]
    closure_dur = drowsy_res["closure_duration"]

    if fatigue_state == FatigueState.HIGH_DROWSINESS_RISK:
        alert_desc = f"Critical Drowsiness (Closed {closure_dur:.1f}s, PERCLOS {perclos*100:.1f}%)"
        st.session_state.alert_manager.trigger_alert(
            AlertSeverity.CRITICAL, alert_desc, timestamp=t_frame_start
        )
        st.session_state.event_logger.log_event(
            "DROWSINESS_CRITICAL", "CRITICAL", alert_desc,
            value=closure_dur, timestamp=t_frame_start
        )
    elif fatigue_state == FatigueState.POSSIBLE_FATIGUE:
        alert_desc = f"Possible Fatigue (PERCLOS {perclos*100:.1f}%)"
        st.session_state.alert_manager.trigger_alert(
            AlertSeverity.WARNING, alert_desc, timestamp=t_frame_start
        )

    st.session_state.session_metrics.record_frame(
        ear=ear_val,
        mar=mar_val,
        perclos=perclos,
        closure_duration=closure_dur,
        is_face_valid=is_face_valid,
        emotion=emotion_label
    )

    latency_ms = (time.time() - t_frame_start) * 1000
    resolved_fps = fps_display if fps_display is not None else (1000.0 / max(1.0, latency_ms))

    ear_plot_data = st.session_state.ear_plot_data
    perclos_plot_data = st.session_state.perclos_plot_data
    ear_plot_data.append(ear_val)
    perclos_plot_data.append(perclos * 100.0)
    if len(ear_plot_data) > 60:
        ear_plot_data.pop(0)
        perclos_plot_data.pop(0)

    telemetry = {
        "fatigue_state": fatigue_state,
        "ear_val": ear_val,
        "mar_val": mar_val,
        "perclos": perclos,
        "blink_count": drowsy_res["blink_count"],
        "blink_rate_bpm": drowsy_res["blink_rate_bpm"],
        "is_yawning": yawn_res["is_yawning"],
        "total_yawns": yawn_res["total_yawns"],
        "yawns_last_60s": yawn_res["yawns_last_60s"],
        "emotion_label": emotion_label,
        "emotion_conf": emotion_conf,
        "is_nodding": is_nodding,
        "pitch_val": pitch_val,
        "fps_display": resolved_fps,
        "latency_ms": latency_ms,
    }
    return frame, overlay_json, telemetry


def _render_telemetry_widgets(
    ui: Dict[str, Any],
    telemetry: Dict[str, Any],
    ear_threshold: float,
    perclos_crit: float,
) -> None:
    """Updates banner, KPI cards, rolling charts, event table, and summary widgets."""
    fatigue_state = telemetry["fatigue_state"]
    if fatigue_state == FatigueState.ALERT:
        ui["banner"].markdown('<div class="badge-alert">🟢 STATE: ALERT & ATTENTIVE</div>', unsafe_allow_html=True)
    elif fatigue_state == FatigueState.POSSIBLE_FATIGUE:
        ui["banner"].markdown('<div class="badge-warning">🟡 STATE: POSSIBLE FATIGUE DETECTED</div>', unsafe_allow_html=True)
    elif fatigue_state == FatigueState.HIGH_DROWSINESS_RISK:
        ui["banner"].markdown('<div class="badge-danger">🔴 STATE: HIGH DROWSINESS RISK — TAKE A BREAK!</div>', unsafe_allow_html=True)
    else:
        ui["banner"].markdown('<div class="badge-nodata">⚪ STATE: INSUFFICIENT VISUAL DATA (NO FACE)</div>', unsafe_allow_html=True)

    ui["kpi_ear"].metric("Eye Aspect Ratio (EAR)", f"{telemetry['ear_val']:.2f}", delta=f"Threshold: {ear_threshold:.2f}")
    ui["kpi_perclos"].metric("PERCLOS (% Closed)", f"{telemetry['perclos']*100:.1f}%", delta=f"Crit: {perclos_crit*100:.0f}%")
    ui["kpi_blinks"].metric("Blink Count (BPM)", f"{telemetry['blink_count']} ({telemetry['blink_rate_bpm']:.0f}/min)")
    ui["kpi_mar"].metric("Mouth Ratio (MAR)", f"{telemetry['mar_val']:.2f}", delta="Yawning" if telemetry["is_yawning"] else "Normal")
    ui["kpi_emotion"].metric("Visible Expression", f"{telemetry['emotion_label'].capitalize()}", delta=f"{telemetry['emotion_conf']*100:.0f}% confidence")
    ui["kpi_yawns"].metric("Total Yawns", f"{telemetry['total_yawns']}", delta=f"{telemetry['yawns_last_60s']} in last 60s")
    ui["kpi_nod"].metric("Head Nodding", "DETECTED" if telemetry["is_nodding"] else "Normal", delta=f"Pitch: {telemetry['pitch_val']:.1f}°")
    ui["kpi_health"].metric("System Health", f"{telemetry['fps_display']:.1f} FPS", delta=f"{telemetry['latency_ms']:.0f} ms latency")

    ear_plot_data = st.session_state.ear_plot_data
    perclos_plot_data = st.session_state.perclos_plot_data
    if ear_plot_data:
        ui["chart_ear"].line_chart(pd.DataFrame({"EAR": ear_plot_data, "Threshold": [ear_threshold] * len(ear_plot_data)}))
        ui["chart_perclos"].line_chart(pd.DataFrame({"PERCLOS %": perclos_plot_data, "Critical %": [perclos_crit * 100.0] * len(perclos_plot_data)}))

    ui["table_events"].dataframe(st.session_state.event_logger.to_dataframe(), width="stretch")
    ui["summary"].json(st.session_state.session_metrics.get_summary())


@st.fragment
def _run_browser_webcam_fragment(
    landmarker: FaceLandmarkerWrapper,
    emotion_clf: EmotionClassifier,
    ear_threshold: float,
    mar_threshold: float,
    perclos_crit: float,
    draw_headpose_overlay: bool,
    draw_bbox_overlay: bool,
    draw_landmarks_overlay: bool,
) -> None:
    """Isolated Streamlit fragment for smooth Browser Webcam streaming without full-page reruns."""
    ui = _build_dashboard_layout()

    with ui["video_slot"]:
        browser_cam = get_browser_webcam_component()
        cam_result = browser_cam(
            key="driveguard_browser_cam",
            data={
                "width": 480,
                "height": 360,
                "interval_ms": 100,
                "overlay": st.session_state.get("browser_last_overlay"),
            },
            on_frame_change=lambda: None,
            on_error_change=lambda: None,
        )

    cam_err = getattr(cam_result, "error", None)
    if cam_err:
        ui["banner"].warning(
            f"{cam_err} — Switch Camera Source to 'Synthetic Test Feed' or run natively for OpenCV."
        )

    frame = decode_data_url_to_bgr(getattr(cam_result, "frame", None))
    if frame is not None:
        t_frame_start = time.time()
        prev_ts = st.session_state.get("last_browser_frame_ts")
        fps_display = (1.0 / max(0.01, t_frame_start - prev_ts)) if prev_ts else None
        st.session_state.last_browser_frame_ts = t_frame_start

        _, overlay_json, telemetry = _process_frame(
            frame=frame,
            t_frame_start=t_frame_start,
            fps_display=fps_display,
            landmarker=landmarker,
            emotion_clf=emotion_clf,
            ear_threshold=ear_threshold,
            mar_threshold=mar_threshold,
            draw_headpose_overlay=draw_headpose_overlay,
            draw_bbox_overlay=draw_bbox_overlay,
            draw_landmarks_overlay=draw_landmarks_overlay,
            render_frame_overlays=False,
        )
        st.session_state.browser_last_overlay = overlay_json
        st.session_state.browser_last_telemetry = telemetry
        _render_telemetry_widgets(ui, telemetry, ear_threshold, perclos_crit)
    else:
        last_telemetry = st.session_state.get("browser_last_telemetry")
        if last_telemetry is not None:
            _render_telemetry_widgets(ui, last_telemetry, ear_threshold, perclos_crit)
        else:
            if not cam_err:
                ui["banner"].info("Starting browser webcam... Allow camera access in your browser if prompted.")
            ui["table_events"].dataframe(st.session_state.event_logger.to_dataframe(), width="stretch")
            ui["summary"].json(st.session_state.session_metrics.get_summary())


def main():
    st.title("🛡️ DriveGuard AI")
    st.caption("Real-Time Drowsiness Detection, Facial Expression Recognition & Driver Fatigue Telemetry")

    with st.sidebar:
        st.header("⚙️ System Settings")

        camera_source = st.radio(
            "Camera Source",
            options=["Browser Webcam", "Local Device (OpenCV)", "Synthetic Test Feed"],
            index=0,
            help="Browser Webcam streams from your browser (works in Docker on Windows/macOS). Local Device uses OpenCV directly on the host.",
        )
        camera_idx = 0
        if camera_source == "Local Device (OpenCV)":
            camera_idx = st.number_input("Camera Device Index", min_value=0, max_value=5, value=0, step=1)
        simulated_mode = camera_source == "Synthetic Test Feed"

        st.markdown("---")
        st.subheader("👁️ Drowsiness & EAR Parameters")
        ear_threshold = st.slider("EAR Closed Threshold", min_value=0.15, max_value=0.35, value=0.22, step=0.01)
        closure_seconds = st.slider("Prolonged Closure Alarm (s)", min_value=1.0, max_value=3.0, value=1.5, step=0.1)
        perclos_warn = st.slider("PERCLOS Warning Threshold", min_value=0.10, max_value=0.30, value=0.15, step=0.01)
        perclos_crit = st.slider("PERCLOS Critical Threshold", min_value=0.15, max_value=0.40, value=0.20, step=0.01)

        st.markdown("---")
        st.subheader("😮 Yawn & Mouth Parameters")
        mar_threshold = st.slider("MAR Yawn Threshold", min_value=0.45, max_value=0.85, value=0.65, step=0.01)
        yawn_duration = st.slider("Min Yawn Duration (s)", min_value=1.0, max_value=3.0, value=1.8, step=0.1)

        st.markdown("---")
        st.subheader("🚨 Advisory & Visual Overlays")
        audio_alert_enabled = st.checkbox("Audio Alert (Buzzer)", value=True)
        draw_landmarks_overlay = st.checkbox("Draw Facial Landmarks", value=True)
        draw_bbox_overlay = st.checkbox("Draw Bounding Box", value=True)
        draw_headpose_overlay = st.checkbox("Estimate Head Nodding", value=True)

        st.markdown("---")
        start_button = st.toggle("🔴 Start Real-Time Monitoring", value=False)

    landmarker = get_face_landmarker()
    emotion_clf = get_emotion_classifier()

    if "drowsiness_engine" not in st.session_state:
        st.session_state.drowsiness_engine = DrowsinessEngine(
            ear_threshold=ear_threshold,
            prolonged_closure_seconds=closure_seconds,
            perclos_warning_threshold=perclos_warn,
            perclos_critical_threshold=perclos_crit
        )
    else:
        st.session_state.drowsiness_engine.ear_threshold = ear_threshold
        st.session_state.drowsiness_engine.prolonged_closure_seconds = closure_seconds
        st.session_state.drowsiness_engine.perclos_warning_threshold = perclos_warn
        st.session_state.drowsiness_engine.perclos_critical_threshold = perclos_crit

    if "yawn_detector" not in st.session_state:
        st.session_state.yawn_detector = YawnDetector(
            mar_threshold=mar_threshold,
            min_yawn_duration_seconds=yawn_duration
        )
    else:
        st.session_state.yawn_detector.mar_threshold = mar_threshold
        st.session_state.yawn_detector.min_yawn_duration = yawn_duration

    if "alert_manager" not in st.session_state:
        st.session_state.alert_manager = AlertManager(audio_enabled=audio_alert_enabled)
    else:
        st.session_state.alert_manager.audio_enabled = audio_alert_enabled

    if "event_logger" not in st.session_state:
        st.session_state.event_logger = EventLogger()
    if "session_metrics" not in st.session_state:
        st.session_state.session_metrics = SessionMetrics()
    if "emotion_smoother" not in st.session_state:
        st.session_state.emotion_smoother = EmotionSmoother(window_size=7)
    if "ear_plot_data" not in st.session_state:
        st.session_state.ear_plot_data = []
    if "perclos_plot_data" not in st.session_state:
        st.session_state.perclos_plot_data = []

    if start_button:
        if landmarker is None or emotion_clf is None:
            st.error("Model initialization failure. Please verify model artifacts in 'models/'.")
            return

        if camera_source == "Browser Webcam":
            _run_browser_webcam_fragment(
                landmarker=landmarker,
                emotion_clf=emotion_clf,
                ear_threshold=ear_threshold,
                mar_threshold=mar_threshold,
                perclos_crit=perclos_crit,
                draw_headpose_overlay=draw_headpose_overlay,
                draw_bbox_overlay=draw_bbox_overlay,
                draw_landmarks_overlay=draw_landmarks_overlay,
            )
            return

        ui = _build_dashboard_layout()
        camera = WebcamCapture(device_index=camera_idx)
        if not simulated_mode:
            opened = camera.start()
            if not opened:
                st.warning(
                    f"Could not open host webcam index {camera_idx} inside this environment. "
                    "Switching to synthetic test feed (or choose 'Browser Webcam' in the sidebar)."
                )
                simulated_mode = True

        try:
            while True:
                t_frame_start = time.time()

                if simulated_mode:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        frame, "DriveGuard Synthetic Feed (No Camera)",
                        (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2
                    )
                    time.sleep(0.04)
                else:
                    ret, frame = camera.read()
                    if not ret or frame is None:
                        st.warning("Frame read failure from webcam.")
                        break

                rendered_frame, _, telemetry = _process_frame(
                    frame=frame,
                    t_frame_start=t_frame_start,
                    fps_display=None if simulated_mode else camera.fps,
                    landmarker=landmarker,
                    emotion_clf=emotion_clf,
                    ear_threshold=ear_threshold,
                    mar_threshold=mar_threshold,
                    draw_headpose_overlay=draw_headpose_overlay,
                    draw_bbox_overlay=draw_bbox_overlay,
                    draw_landmarks_overlay=draw_landmarks_overlay,
                    render_frame_overlays=True,
                )
                frame_rgb = cv2.cvtColor(rendered_frame, cv2.COLOR_BGR2RGB)
                ui["video"].image(frame_rgb, channels="RGB", width="stretch")
                _render_telemetry_widgets(ui, telemetry, ear_threshold, perclos_crit)

        finally:
            camera.release()
            logger.info("Camera released after session stop.")
    else:
        st.session_state.pop("browser_last_overlay", None)
        st.session_state.pop("browser_last_telemetry", None)
        st.session_state.pop("last_browser_frame_ts", None)
        ui = _build_dashboard_layout()
        ui["banner"].info("Monitoring session is stopped. Click 'Start Real-Time Monitoring' in the sidebar to activate webcam monitoring.")
        ui["table_events"].dataframe(st.session_state.event_logger.to_dataframe(), width="stretch")
        ui["summary"].json(st.session_state.session_metrics.get_summary())


if __name__ == "__main__":
    main()
