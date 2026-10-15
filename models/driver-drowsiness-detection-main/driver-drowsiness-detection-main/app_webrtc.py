"""Browser-camera (WebRTC) version of the drowsiness detector.

Unlike app.py (which opens the *server's* webcam via cv2.VideoCapture and only
works locally), this streams the *browser's* camera to the server, so it can be
deployed as a shareable link (Hugging Face Spaces, a VPS, etc.).

Run locally:   streamlit run app_webrtc.py
Deploy:        push to Hugging Face Spaces (Docker SDK) and set HF_TOKEN as a
               Space secret — the free Cloudflare TURN relay is then auto-configured.

Because frames are processed server-side and only the (annotated) video is sent
back to the browser, the alarm is rendered *onto the video frame* so it always
reaches the client. Optional server-side sound is available for local use.
"""
import threading
import time

import av
import cv2
import dlib
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from src import DrowsinessDetector, DetectorConfig, LandmarkExtractor, AlarmPlayer
from src.paths import SHAPE_PREDICTOR
from src.colors import BGR, HEX, TEXT_HEX, LABEL

st.set_page_config(page_title="Drowsiness Detection (WebRTC)", page_icon="🚗", layout="wide")

def _get_rtc_config():
    """Auto-configure ICE servers.

    On Hugging Face Spaces with HF_TOKEN set, uses the free Cloudflare TURN
    relay (10 GB/month) — required because Spaces sits behind a proxy that
    blocks direct P2P. Falls back to Google STUN for local / LAN use.
    """
    try:
        from streamlit_webrtc.credentials import get_available_ice_servers
        ice = get_available_ice_servers()
        if ice:
            return {"iceServers": ice}
    except Exception:
        pass
    return {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


RTC_CONFIG = _get_rtc_config()


@st.cache_resource(show_spinner="Loading face-landmark model…")
def get_extractor():
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(SHAPE_PREDICTOR)
    return LandmarkExtractor(detector=detector, predictor=predictor)


# ----------------------------------------------------------------------------
# Sidebar -> DetectorConfig
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Controls")
mirror = st.sidebar.checkbox("Mirror image", value=True)

st.sidebar.subheader("Eye closure")
ear_thresh = st.sidebar.slider("Eye-closed threshold (EAR)", 0.10, 0.40, 0.25, 0.01)
alarm_seconds = st.sidebar.slider("Alarm after eyes closed for (s)", 0.5, 5.0, 1.5, 0.1)

with st.sidebar.expander("😮 Yawn detection", expanded=True):
    yawn_on = st.checkbox("Enable", value=True, key="yawn_on")
    mar_thresh = st.slider("Mouth-open threshold (MAR)", 0.3, 1.0, 0.6, 0.05)
    yawn_seconds = st.slider("Count yawn after mouth open for (s)", 0.5, 3.0, 1.2, 0.1)

with st.sidebar.expander("🙇 Head-nod detection", expanded=True):
    nod_on = st.checkbox("Enable", value=True, key="nod_on")
    nod_sensitivity = st.slider("Head-drop sensitivity (%)", 5, 40, 18, 1) / 100.0
    nod_seconds = st.slider("Alarm after head down for (s)", 0.5, 3.0, 1.2, 0.1)

with st.sidebar.expander("📉 PERCLOS", expanded=True):
    perclos_on = st.checkbox("Enable", value=True, key="perclos_on")
    perclos_window = st.slider("Window (s)", 10, 120, 30, 5)
    perclos_thresh = st.slider("Fatigue threshold (%)", 5, 50, 20, 1) / 100.0

server_sound = st.sidebar.checkbox("Play alarm sound on server (local use only)", value=False,
                                   help="Only audible where the app is running, not on remote clients.")

config = DetectorConfig(
    ear_thresh=ear_thresh, alarm_seconds=alarm_seconds,
    yawn_enabled=yawn_on, mar_thresh=mar_thresh, yawn_seconds=yawn_seconds,
    nod_enabled=nod_on, nod_sensitivity=nod_sensitivity, nod_seconds=nod_seconds,
    perclos_enabled=perclos_on, perclos_window=perclos_window, perclos_thresh=perclos_thresh,
)


# ----------------------------------------------------------------------------
# Video processor — runs in the WebRTC worker thread, one call per frame
# ----------------------------------------------------------------------------
class DrowsyProcessor:
    def __init__(self):
        self.detector = DrowsinessDetector(extractor=get_extractor())
        self.config = DetectorConfig()
        self.mirror = True
        self.server_sound = False
        self.alarm = AlarmPlayer()
        self._lock = threading.Lock()
        self.latest = None  # FrameResult, read by the main thread for metrics

    def _draw(self, img, res):
        h, w = img.shape[:2]
        if res.face_found:
            cv2.drawContours(img, [cv2.convexHull(res.left_eye)], -1, (0, 255, 0), 1)
            cv2.drawContours(img, [cv2.convexHull(res.right_eye)], -1, (0, 255, 0), 1)
            cv2.drawContours(img, [cv2.convexHull(res.mouth)], -1, (255, 180, 0), 1)
            cv2.putText(img, f"EAR {res.ear:.2f}  MAR {res.mar:.2f}  "
                        f"PERCLOS {res.perclos*100:.0f}%  Yawns {res.yawns}",
                        (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        cv2.putText(img, res.status.upper().replace("_", " "), (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, BGR.get(res.status, (255, 255, 255)), 2)

        if res.status == "fatigue":
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), BGR["fatigue"], 6)
        if res.alarm:
            # bold flashing overlay guaranteed to reach the browser; flashes
            # faster and fills more strongly the longer the alarm persists
            flash_hz = 1 + res.alarm_level          # 2..4 Hz
            fill = 0.20 + 0.12 * (res.alarm_level - 1)
            if int(time.time() * flash_hz) % 2 == 0:
                overlay = img.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), BGR["drowsy"], -1)
                cv2.addWeighted(overlay, fill, img, 1 - fill, 0, img)
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), BGR["drowsy"], 8 + 4 * res.alarm_level)
            bang = "!" * res.alarm_level
            cv2.putText(img, f"WAKE UP{bang} ({res.alarm_reason})", (int(w * 0.06), int(h * 0.5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        return img

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if self.mirror:
            img = cv2.flip(img, 1)
        self.detector.config = self.config
        res = self.detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), time.time())
        img = self._draw(img, res)

        if self.server_sound:
            if res.alarm:
                self.alarm.set_volume(min(1.0, 0.6 + 0.2 * (res.alarm_level - 1)))
                self.alarm.play()
            else:
                self.alarm.stop()
        with self._lock:
            self.latest = res
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def snapshot(self):
        with self._lock:
            return self.latest


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🚗 Driver Drowsiness Detection — Browser Camera (WebRTC)")
st.caption("Uses your browser's camera, so it works over the network / when deployed. "
           "Click **START**, allow camera access, and sit upright for a few seconds.")

ctx = webrtc_streamer(
    key="drowsiness",
    mode=WebRtcMode.SENDRECV,
    frontend_rtc_configuration=RTC_CONFIG,   # browser peer
    server_rtc_configuration=RTC_CONFIG,     # server (aiortc) peer — needed on HF Spaces
    video_processor_factory=DrowsyProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

status_slot = st.empty()
c1, c2, c3, c4 = st.columns(4)
m_ear, m_mar, m_perclos = c1.empty(), c2.empty(), c3.empty()
m_yawn, m_eps = c4.empty(), st.empty()


# Push live config into the running processor and poll metrics while playing.
if ctx.video_processor:
    ctx.video_processor.config = config
    ctx.video_processor.mirror = mirror
    ctx.video_processor.server_sound = server_sound

    while ctx.state.playing:
        vp = ctx.video_processor
        if vp is None:
            break
        vp.config = config
        vp.mirror = mirror
        vp.server_sound = server_sound
        res = vp.snapshot()
        if res is not None:
            bg = HEX.get(res.status, "#57606a")
            fg = TEXT_HEX.get(res.status, "#ffffff")
            text = LABEL.get(res.status, "…")
            status_slot.markdown(
                f'<div style="padding:0.6rem;border-radius:0.5rem;text-align:center;'
                f'font-size:1.5rem;font-weight:700;color:{fg};background:{bg};">{text}</div>',
                unsafe_allow_html=True)
            m_ear.metric("EAR", f"{res.ear:.3f}" if res.ear is not None else "—")
            m_mar.metric("MAR", f"{res.mar:.3f}" if res.mar is not None else "—")
            m_perclos.metric("PERCLOS", f"{res.perclos*100:.0f}%")
            m_yawn.metric("Yawns", res.yawns)
            m_eps.metric("Drowsy episodes", res.episodes)
        time.sleep(0.15)
else:
    st.info("Press **START** above and allow camera access to begin monitoring.")
