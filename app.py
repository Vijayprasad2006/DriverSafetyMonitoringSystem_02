"""DriveGuard AI — Real-Time Drowsiness Detection, Facial Expression Recognition & Fatigue Monitoring Dashboard."""

import os
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.alerts.alert_manager import AlertManager, AlertSeverity
from src.analytics.event_logger import EventLogger
from src.analytics.session_metrics import SessionMetrics
from src.camera.webcam import WebcamCapture
from src.detection.drowsiness_engine import DrowsinessEngine, FatigueState
from src.detection.temporal_smoothing import EmotionSmoother, TemporalSmoother
from src.detection.yawn_detector import YawnDetector
from src.models.emotion_classifier import EmotionClassifier
from src.utils.logging_config import setup_logger
from src.vision.eye_metrics import compute_eye_metrics
from src.vision.face_landmarks import FaceLandmarkerWrapper
from src.vision.head_pose import estimate_head_pose
from src.vision.mouth_metrics import compute_mouth_metrics

logger = setup_logger("App")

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
    /* Dark Theme Accent Styling */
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


def main():
    # Header & System Health Bar
    st.title("🛡️ DriveGuard AI")
    st.caption("Real-Time Drowsiness Detection, Facial Expression Recognition & Driver Fatigue Telemetry")

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ System Settings")
        
        # Camera Settings
        camera_idx = st.number_input("Camera Device Index", min_value=0, max_value=5, value=0, step=1)
        simulated_mode = st.checkbox("Simulate camera test feed (synthetic)", value=False)
        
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

    # Initialize Engine Components
    landmarker = get_face_landmarker()
    emotion_clf = get_emotion_classifier()

    # Session State Persistence
    if "drowsiness_engine" not in st.session_state:
        st.session_state.drowsiness_engine = DrowsinessEngine(
            ear_threshold=ear_threshold,
            prolonged_closure_seconds=closure_seconds,
            perclos_warning_threshold=perclos_warn,
            perclos_critical_threshold=perclos_crit
        )
    else:
        # Update dynamic parameters from sliders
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

    # Main Dashboard Layout
    banner_placeholder = st.empty()
    col_video, col_telemetry = st.columns([1.3, 1.0])

    with col_video:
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

    # Lower Section: Real-Time Charts & Event History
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

    # Monitoring Execution Loop
    if start_button:
        if landmarker is None or emotion_clf is None:
            st.error("Model initialization failure. Please verify model artifacts in 'models/'.")
            return

        camera = WebcamCapture(device_index=camera_idx)
        if not simulated_mode:
            opened = camera.start()
            if not opened:
                st.warning(f"Could not open physical webcam index {camera_idx}. Switching to synthetic test feed.")
                simulated_mode = True

        # Telemetry rolling history for plots
        ear_plot_data: List[float] = []
        perclos_plot_data: List[float] = []

        try:
            while True:
                t_frame_start = time.time()
                
                if simulated_mode:
                    # Generate synthetic testing frame
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        frame, "DriveGuard Synthetic Feed (No Camera)",
                        (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2
                    )
                    ret = True
                    time.sleep(0.04) # ~25 FPS
                else:
                    ret, frame = camera.read()
                    if not ret or frame is None:
                        st.warning("Frame read failure from webcam.")
                        break

                # Landmark and Blendshape Extraction
                face_data = landmarker.process_frame(frame)
                is_face_valid = face_data is not None

                ear_val = 0.0
                mar_val = 0.0
                pitch_val = 0.0
                is_nodding = False
                emotion_label = "None"
                emotion_conf = 0.0

                if is_face_valid:
                    landmarks = face_data["landmarks"]
                    blendshapes = face_data["blendshapes"]
                    bbox = face_data["bbox"]

                    # Eye Metrics
                    eye_res = compute_eye_metrics(landmarks, closed_threshold=ear_threshold)
                    ear_val = float(eye_res["combined_ear"])

                    # Mouth Metrics
                    mouth_res = compute_mouth_metrics(landmarks, yawn_threshold=mar_threshold)
                    mar_val = float(mouth_res["mar"])

                    # Head Pose
                    if draw_headpose_overlay:
                        pose_res = estimate_head_pose(landmarks, frame.shape[:2])
                        pitch_val = pose_res["pitch"]
                        is_nodding = pose_res["is_nodding"]

                    # Expression Classification
                    raw_pred = emotion_clf.predict(blendshapes)
                    smoothed_emotion_res = st.session_state.emotion_smoother.update(
                        raw_pred["raw_emotion"], raw_pred["probabilities"]
                    )
                    emotion_label = smoothed_emotion_res["smoothed_emotion"]
                    emotion_conf = smoothed_emotion_res["confidence"]

                    # Visual Overlays
                    if draw_bbox_overlay and bbox:
                        bx, by, bw, bh = bbox
                        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 128), 2)

                    if draw_landmarks_overlay:
                        frame = landmarker.draw_landmarks(frame, landmarks, draw_mesh=False)

                    # On-screen HUD text
                    cv2.putText(
                        frame, f"EAR: {ear_val:.2f} | MAR: {mar_val:.2f}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
                    )
                    cv2.putText(
                        frame, f"Expression: {emotion_label} ({emotion_conf*100:.0f}%)",
                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2
                    )

                # Detection Engines Update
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

                # Log Critical Events & Trigger Alerts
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

                # Record Telemetry in Session Metrics
                st.session_state.session_metrics.record_frame(
                    ear=ear_val,
                    mar=mar_val,
                    perclos=perclos,
                    closure_duration=closure_dur,
                    is_face_valid=is_face_valid,
                    emotion=emotion_label
                )

                # Measure Performance
                latency_ms = (time.time() - t_frame_start) * 1000
                fps_display = camera.fps if not simulated_mode else (1000.0 / max(1.0, latency_ms))

                # Update State Badge
                if fatigue_state == FatigueState.ALERT:
                    banner_placeholder.markdown('<div class="badge-alert">🟢 STATE: ALERT & ATTENTIVE</div>', unsafe_allow_html=True)
                elif fatigue_state == FatigueState.POSSIBLE_FATIGUE:
                    banner_placeholder.markdown('<div class="badge-warning">🟡 STATE: POSSIBLE FATIGUE DETECTED</div>', unsafe_allow_html=True)
                elif fatigue_state == FatigueState.HIGH_DROWSINESS_RISK:
                    banner_placeholder.markdown('<div class="badge-danger">🔴 STATE: HIGH DROWSINESS RISK — TAKE A BREAK!</div>', unsafe_allow_html=True)
                else:
                    banner_placeholder.markdown('<div class="badge-nodata">⚪ STATE: INSUFFICIENT VISUAL DATA (NO FACE)</div>', unsafe_allow_html=True)

                # Update KPI Cards
                kpi_ear.metric("Eye Aspect Ratio (EAR)", f"{ear_val:.2f}", delta=f"Threshold: {ear_threshold:.2f}")
                kpi_perclos.metric("PERCLOS (% Closed)", f"{perclos*100:.1f}%", delta=f"Crit: {perclos_crit*100:.0f}%")
                kpi_blinks.metric("Blink Count (BPM)", f"{drowsy_res['blink_count']} ({drowsy_res['blink_rate_bpm']:.0f}/min)")
                kpi_mar.metric("Mouth Ratio (MAR)", f"{mar_val:.2f}", delta="Yawning" if yawn_res["is_yawning"] else "Normal")
                kpi_emotion.metric("Visible Expression", f"{emotion_label.capitalize()}", delta=f"{emotion_conf*100:.0f}% confidence")
                kpi_yawns.metric("Total Yawns", f"{yawn_res['total_yawns']}", delta=f"{yawn_res['yawns_last_60s']} in last 60s")
                kpi_nod.metric("Head Nodding", "DETECTED" if is_nodding else "Normal", delta=f"Pitch: {pitch_val:.1f}°")
                kpi_health.metric("System Health", f"{fps_display:.1f} FPS", delta=f"{latency_ms:.0f} ms latency")

                # Update Video Frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                # Update Rolling Charts
                ear_plot_data.append(ear_val)
                perclos_plot_data.append(perclos * 100.0)
                if len(ear_plot_data) > 60:
                    ear_plot_data.pop(0)
                    perclos_plot_data.pop(0)

                chart_ear.line_chart(pd.DataFrame({"EAR": ear_plot_data, "Threshold": [ear_threshold] * len(ear_plot_data)}))
                chart_perclos.line_chart(pd.DataFrame({"PERCLOS %": perclos_plot_data, "Critical %": [perclos_crit * 100.0] * len(perclos_plot_data)}))

                # Update Event Log Table
                table_events.dataframe(st.session_state.event_logger.to_dataframe(), use_container_width=True)

                # Update Session Summary
                summary = st.session_state.session_metrics.get_summary()
                summary_placeholder.json(summary)

        finally:
            camera.release()
            logger.info("Camera released after session stop.")
    else:
        banner_placeholder.info("Monitoring session is stopped. Click 'Start Real-Time Monitoring' in the sidebar to activate webcam monitoring.")
        # Show existing event log and summary
        table_events.dataframe(st.session_state.event_logger.to_dataframe(), use_container_width=True)
        summary = st.session_state.session_metrics.get_summary()
        summary_placeholder.json(summary)


if __name__ == "__main__":
    main()
