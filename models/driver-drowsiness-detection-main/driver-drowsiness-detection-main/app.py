import time
from datetime import datetime

import cv2
import dlib
import numpy as np
import streamlit as st
from imutils import face_utils

from src import DrowsinessDetector, DetectorConfig, LandmarkExtractor, AlarmPlayer
from src.geometry import eye_aspect_ratio, largest_face
from src.paths import SHAPE_PREDICTOR
from src.colors import BGR

# ----------------------------------------------------------------------------
# Page config + styling
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Driver Drowsiness Detection", page_icon="🚗", layout="wide")

st.markdown(
    """
    <style>
    .status-badge {padding:0.6rem 1rem;border-radius:0.6rem;text-align:center;
        font-size:1.6rem;font-weight:700;letter-spacing:0.5px;color:white;}
    /* Okabe-Ito colorblind-safe palette (see src/colors.py) */
    .status-awake  {background:#0072b2;color:#fff;}
    .status-drowsy {background:#d55e00;color:#fff;animation:flash 0.6s infinite;}
    .status-fatigue{background:#e69f00;color:#111;}
    .status-noface {background:#8b949e;color:#111;}
    .status-idle   {background:#57606a;color:#fff;}
    .alarm-banner  {padding:1.2rem;border-radius:0.6rem;text-align:center;
        font-size:2rem;font-weight:800;color:white;background:#d55e00;animation:flash 0.5s infinite;}
    .warn-banner   {padding:0.9rem;border-radius:0.6rem;text-align:center;
        font-size:1.4rem;font-weight:700;color:#111;background:#e69f00;}
    @keyframes flash {0%,100%{opacity:1;}50%{opacity:0.45;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Cached heavy resources
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading face-landmark model…")
def get_extractor():
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(SHAPE_PREDICTOR)
    return LandmarkExtractor(detector=detector, predictor=predictor)


@st.cache_resource(show_spinner=False)
def get_alarm():
    return AlarmPlayer()


@st.cache_resource(show_spinner="Loading YOLO eye model…")
def get_yolo():
    from src.yolo_eyes import YoloEyeDetector
    return YoloEyeDetector()


# ----------------------------------------------------------------------------
# Session state (persist the detector so counters/baseline survive reruns)
# ----------------------------------------------------------------------------
st.session_state.setdefault("running", False)
if "detector" not in st.session_state:
    st.session_state.detector = DrowsinessDetector(extractor=get_extractor())
st.session_state.setdefault("calibrated_thresh", None)

detector: DrowsinessDetector = st.session_state.detector


def start():        st.session_state.running = True
def stop():         st.session_state.running = False
def reset_stats():  detector.reset_counts()


# ----------------------------------------------------------------------------
# Sidebar controls -> DetectorConfig
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Controls")
cam_index = st.sidebar.selectbox("Camera", [0, 1, 2], 0, help="Change if the wrong camera opens.")
mirror = st.sidebar.checkbox("Mirror image", value=True)
perf_mode = st.sidebar.checkbox("⚡ Performance mode", value=False,
                                help="Detect faces on a downscaled frame — faster on weak "
                                     "CPUs, same model and signals.")

st.sidebar.subheader("Eye closure")
default_thresh = st.session_state.calibrated_thresh or 0.25
ear_thresh = st.sidebar.slider("Eye-closed threshold (EAR)", 0.10, 0.40, float(default_thresh), 0.01)
alarm_seconds = st.sidebar.slider("Alarm after eyes closed for (s)", 0.5, 5.0, 1.5, 0.1)

with st.sidebar.expander("😮 Yawn detection", expanded=True):
    yawn_on = st.checkbox("Enable", value=True, key="yawn_on")
    mar_thresh = st.slider("Mouth-open threshold (MAR)", 0.3, 1.0, 0.6, 0.05)
    yawn_seconds = st.slider("Count yawn after mouth open for (s)", 0.5, 3.0, 1.2, 0.1)

with st.sidebar.expander("🙇 Head-nod detection", expanded=True):
    nod_on = st.checkbox("Enable", value=True, key="nod_on")
    nod_sensitivity = st.slider("Head-drop sensitivity (%)", 5, 40, 18, 1,
                                help="Lower = more sensitive. Self-calibrates while you're alert.") / 100.0
    nod_seconds = st.slider("Alarm after head down for (s)", 0.5, 3.0, 1.2, 0.1)

with st.sidebar.expander("📉 PERCLOS", expanded=True):
    perclos_on = st.checkbox("Enable", value=True, key="perclos_on")
    perclos_window = st.slider("Window (s)", 10, 120, 30, 5)
    perclos_thresh = st.slider("Fatigue threshold (%)", 5, 50, 20, 1) / 100.0

with st.sidebar.expander("🔬 YOLO fusion", expanded=False):
    fusion_on = st.checkbox("Fuse YOLO eye detector", value=False,
                            help="More robust to glasses/head-pose/low-light and covers "
                                 "frames where dlib loses the face. Slower (runs YOLO each frame).")
    fusion_mode = st.radio("Combine rule", ["or", "and"], index=0, horizontal=True,
                           help="'or' = alert if either says closed (sensitive). "
                                "'and' = only if both agree (fewer false alarms).")

volume = st.sidebar.slider("Alarm volume", 0.0, 1.0, 0.8, 0.05)

st.sidebar.divider()
calibrate_clicked = st.sidebar.button("🎯 Calibrate EAR (eyes OPEN 3 s)", use_container_width=True)
if st.session_state.calibrated_thresh:
    st.sidebar.caption(f"Calibrated EAR threshold: {st.session_state.calibrated_thresh:.3f}")
st.sidebar.button("↺ Reset stats", on_click=reset_stats, use_container_width=True)

# Push the live slider values into the shared detector's config
detector.config = DetectorConfig(
    ear_thresh=ear_thresh, alarm_seconds=alarm_seconds,
    yawn_enabled=yawn_on, mar_thresh=mar_thresh, yawn_seconds=yawn_seconds,
    nod_enabled=nod_on, nod_sensitivity=nod_sensitivity, nod_seconds=nod_seconds,
    perclos_enabled=perclos_on, perclos_window=perclos_window, perclos_thresh=perclos_thresh,
    fusion_enabled=fusion_on, fusion_mode=fusion_mode,
)
detector.extractor.detect_scale = 0.5 if perf_mode else 1.0

# ----------------------------------------------------------------------------
# Header + start/stop
# ----------------------------------------------------------------------------
st.title("🚗 Driver Drowsiness Detection")
st.caption("Multi-signal fatigue monitoring: eye closure • yawning • head-nod • PERCLOS.")

c1, c2, _ = st.columns([1, 1, 4])
c1.button("▶ Start", on_click=start, use_container_width=True, disabled=st.session_state.running)
c2.button("⏹ Stop", on_click=stop, use_container_width=True, disabled=not st.session_state.running)

alarm = get_alarm()
if alarm.error:
    st.warning(f"Audio disabled ({alarm.error}). Visual alarm still works.")

video_col, info_col = st.columns([3, 1])
FRAME_WINDOW = video_col.empty()
alarm_slot = video_col.empty()
status_slot = info_col.empty()
mA, mB = info_col.columns(2)
m_ear, m_mar = mA.empty(), mB.empty()
m_head, m_perclos = mA.empty(), mB.empty()
m_yawn, m_eps = mA.empty(), mB.empty()
m_fps = info_col.empty()

_BADGE = {"idle": ("idle", "⏸ IDLE"), "no_face": ("noface", "👤 NO FACE"),
          "awake": ("awake", "✅ AWAKE"), "fatigue": ("fatigue", "😴 FATIGUE"),
          "drowsy": ("drowsy", "⚠️ DROWSY")}


def set_status(status):
    kind, text = _BADGE[status]
    status_slot.markdown(f'<div class="status-badge status-{kind}">{text}</div>',
                         unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Calibration (EAR baseline) — uses the shared extractor + geometry
# ----------------------------------------------------------------------------
def run_calibration():
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        st.error(f"Could not open camera {cam_index}.")
        return
    extractor = get_extractor()
    samples, t_end = [], time.time() + 3.0
    with st.spinner("Keep your eyes OPEN and look at the camera…"):
        while time.time() < t_end:
            ok, frame = cap.read()
            if not ok:
                break
            shape = extractor.extract(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if shape is not None:
                ear = (eye_aspect_ratio(shape[36:42]) + eye_aspect_ratio(shape[42:48])) / 2.0
                samples.append(ear)
    cap.release()
    if len(samples) < 5:
        st.error("Calibration failed — face not detected clearly. Try again in better light.")
        return
    open_ear = float(np.median(samples))
    st.session_state.calibrated_thresh = round(open_ear * 0.75, 3)
    st.success(f"Calibrated! Open-eye EAR ≈ {open_ear:.3f} → "
               f"threshold {st.session_state.calibrated_thresh:.3f}.")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
if calibrate_clicked:
    run_calibration()

def render_event_log():
    """U6 — timestamped log of drowsy episodes with CSV export."""
    if not detector.events:
        return
    rows, csv_lines = [], ["num,time,reason,duration_s"]
    for i, e in enumerate(detector.events, 1):
        ts = datetime.fromtimestamp(e["start"]).strftime("%Y-%m-%d %H:%M:%S")
        dur = f"{e['duration']:.1f}" if e.get("duration") else ""
        rows.append({"#": i, "Time": ts, "Reason": e["reason"],
                     "Duration (s)": dur or "ongoing"})
        csv_lines.append(f'{i},{ts},{e["reason"]},{dur}')
    with st.expander(f"📋 Drowsy episode log ({len(detector.events)})", expanded=True):
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download log (CSV)", "\n".join(csv_lines) + "\n",
                           file_name="drowsy_episode_log.csv", mime="text/csv")


if not st.session_state.running:
    set_status("idle")
    m_eps.metric("Episodes", detector.episodes)
    m_yawn.metric("Yawns", detector.yawns)
    video_col.info("Press **▶ Start** to begin. Tip: **Calibrate** first, and let the "
                   "head-nod baseline settle for a few seconds while sitting upright.")
    render_event_log()
else:
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        st.error(f"❌ Could not open camera {cam_index}. Close other apps using the "
                 "webcam, or pick a different camera index.")
        st.session_state.running = False
    else:
        detector.reset_runtime()          # avoid stale-timer false alarms
        alarm.set_volume(volume)
        yolo = get_yolo() if fusion_on else None
        if fusion_on and not yolo.available:
            st.warning(f"YOLO fusion unavailable ({yolo.error}). Using landmarks only.")
            yolo = None
        prev_t = time.time()
        fps = 0.0
        try:
            while st.session_state.running:
                ok, frame = cap.read()
                if not ok:
                    st.error("⚠️ Lost the camera feed.")
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                now = time.time()

                yolo_closed = None
                if yolo is not None:
                    yolo_closed, yboxes = yolo.detect(frame)
                    for (x1, y1, x2, y2), label in yboxes:
                        col = BGR["drowsy"] if label in ("close", "closed_eye") else BGR["awake"]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1)

                res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), now,
                                       yolo_closed=yolo_closed)

                # Draw landmark overlays
                if res.face_found:
                    cv2.drawContours(frame, [cv2.convexHull(res.left_eye)], -1, (0, 255, 0), 1)
                    cv2.drawContours(frame, [cv2.convexHull(res.right_eye)], -1, (0, 255, 0), 1)
                    cv2.drawContours(frame, [cv2.convexHull(res.mouth)], -1, (255, 180, 0), 1)

                # Alarm + banners (escalates with res.alarm_level)
                if res.alarm:
                    lvl = res.alarm_level
                    cv2.putText(frame, f"ALERT! {res.alarm_reason}", (10, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, BGR["drowsy"], 3)
                    texts = {1: "⚠️ WAKE UP!", 2: "⚠️⚠️ WAKE UP!!", 3: "🚨 WAKE UP NOW!!! 🚨"}
                    speeds = {1: "0.6s", 2: "0.4s", 3: "0.25s"}
                    alarm_slot.markdown(
                        f'<div class="alarm-banner" style="animation-duration:{speeds.get(lvl, "0.25s")};">'
                        f'{texts.get(lvl, texts[3])} ({res.alarm_reason})</div>',
                        unsafe_allow_html=True)
                    alarm.set_volume(min(1.0, volume + 0.15 * (lvl - 1)))  # louder as it escalates
                    alarm.play()
                else:
                    alarm.stop()
                    if res.status == "fatigue":
                        alarm_slot.markdown(
                            '<div class="warn-banner">Signs of fatigue — take a break soon</div>',
                            unsafe_allow_html=True)
                    else:
                        alarm_slot.empty()

                set_status(res.status)

                # Metrics
                dt = now - prev_t
                prev_t = now
                fps = (0.9 * fps + 0.1 / dt) if dt > 0 else fps
                m_ear.metric("EAR", f"{res.ear:.3f}" if res.ear is not None else "—")
                m_mar.metric("MAR", f"{res.mar:.3f}" if res.mar is not None else "—")
                m_head.metric("Head drop", f"{res.head_drop_pct*100:.0f}%" if res.face_found and nod_on else "—")
                m_perclos.metric("PERCLOS", f"{res.perclos*100:.0f}%")
                m_yawn.metric("Yawns", res.yawns)
                m_eps.metric("Episodes", res.episodes)
                m_fps.metric("FPS", f"{fps:.1f}",
                             help=f"eye source: {res.eye_source}" if res.eye_source else None)

                FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                   channels="RGB", use_container_width=True)
        finally:
            cap.release()
            alarm.stop()
