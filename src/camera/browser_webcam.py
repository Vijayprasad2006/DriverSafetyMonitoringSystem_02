"""Browser-side webcam capture via Streamlit Components v2 (no extra UDP ports required)."""

import base64
from typing import Any, Optional
import cv2
import numpy as np
import streamlit as st

_COMPONENT_NAME = "driveguard_browser_webcam"

_HTML = """
<div class="dg-cam-shell">
  <div class="dg-cam-bar">
    <span class="dg-cam-dot" id="dg-dot"></span>
    <span class="dg-cam-status" id="dg-status">Requesting browser camera permission...</span>
  </div>
  <div class="dg-cam-stage">
    <video id="dg-video" class="dg-cam-video" autoplay playsinline muted></video>
    <canvas id="dg-overlay" class="dg-cam-overlay"></canvas>
  </div>
  <canvas id="dg-capture" style="display:none;"></canvas>
</div>
"""

_CSS = """
.dg-cam-shell {
  width: 100%;
  background: #0d1117;
  border: 1px solid #2d333b;
  border-radius: 10px;
  overflow: hidden;
  margin-bottom: 8px;
}
.dg-cam-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  background: #1a1e24;
  border-bottom: 1px solid #2d333b;
  font-size: 0.88rem;
  color: #e6edf3;
}
.dg-cam-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #d29922;
  flex-shrink: 0;
}
.dg-cam-dot.live {
  background: #3fb950;
}
.dg-cam-dot.err {
  background: #f85149;
}
.dg-cam-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 4 / 3;
  background: #0d1117;
}
.dg-cam-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.dg-cam-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}
"""

_JS = """
export default function(component) {
  const { data, parentElement, setTriggerValue, setStateValue } = component;
  const video = parentElement.querySelector("#dg-video");
  const overlayCanvas = parentElement.querySelector("#dg-overlay");
  const captureCanvas = parentElement.querySelector("#dg-capture");
  const statusEl = parentElement.querySelector("#dg-status");
  const dotEl = parentElement.querySelector("#dg-dot");

  const reqW = (data && data.width) || 480;
  const reqH = (data && data.height) || 360;
  const intervalMs = (data && data.interval_ms) || 100;

  const setStatus = (text, cls) => {
    if (statusEl) statusEl.textContent = text;
    if (dotEl) {
      dotEl.classList.remove("live", "err");
      if (cls) dotEl.classList.add(cls);
    }
  };

  const drawOverlay = (overlay) => {
    if (!overlayCanvas) return;
    const cw = overlayCanvas.clientWidth || video.videoWidth || reqW;
    const ch = overlayCanvas.clientHeight || video.videoHeight || reqH;
    if (overlayCanvas.width !== cw) overlayCanvas.width = cw;
    if (overlayCanvas.height !== ch) overlayCanvas.height = ch;

    const ctx = overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);
    if (!overlay) return;

    const fw = overlay.frame_w || cw;
    const fh = overlay.frame_h || ch;
    const sx = cw / fw;
    const sy = ch / fh;

    if (overlay.bbox) {
      const [bx, by, bw, bh] = overlay.bbox;
      ctx.strokeStyle = "#00ff80";
      ctx.lineWidth = 2;
      ctx.strokeRect(bx * sx, by * sy, bw * sx, bh * sy);
    }

    if (Array.isArray(overlay.landmarks)) {
      ctx.fillStyle = "#00ff80";
      for (const pt of overlay.landmarks) {
        ctx.beginPath();
        ctx.arc(pt[0] * sx, pt[1] * sy, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (overlay.hud_top) {
      ctx.fillStyle = "rgba(13, 17, 23, 0.72)";
      ctx.fillRect(8, 8, Math.min(cw - 16, 330), overlay.hud_sub ? 52 : 28);
      ctx.font = "bold 14px sans-serif";
      ctx.fillStyle = "#00ffff";
      ctx.fillText(overlay.hud_top, 16, 28);
      if (overlay.hud_sub) {
        ctx.font = "bold 13px sans-serif";
        ctx.fillStyle = "#ffc800";
        ctx.fillText(overlay.hud_sub, 16, 49);
      }
    }
  };

  let state = parentElement._dgState;
  if (!state) {
    state = {
      stream: null,
      timerId: null,
      disposed: false,
      ready: false,
      lastError: null,
    };
    parentElement._dgState = state;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const msg = "Browser camera API unavailable. Open via http://localhost:8501 or HTTPS.";
      setStatus(msg, "err");
      if (state.lastError !== msg) {
        state.lastError = msg;
        setStateValue("error", msg);
      }
    } else {
      const captureAndSchedule = () => {
        if (state.disposed) return;
        if (
          state.ready &&
          video &&
          video.readyState >= 2 &&
          video.videoWidth > 0
        ) {
          const capCtx = captureCanvas.getContext("2d");
          const scale = Math.min(1, reqW / video.videoWidth);
          const w = Math.max(1, Math.round(video.videoWidth * scale));
          const h = Math.max(1, Math.round(video.videoHeight * scale));
          captureCanvas.width = w;
          captureCanvas.height = h;
          capCtx.drawImage(video, 0, 0, w, h);
          const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.68);
          setTriggerValue("frame", dataUrl);
        }
        state.timerId = window.setTimeout(captureAndSchedule, intervalMs);
      };

      navigator.mediaDevices
        .getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
          audio: false,
        })
        .then((mediaStream) => {
          if (state.disposed) {
            mediaStream.getTracks().forEach((t) => t.stop());
            return;
          }
          state.stream = mediaStream;
          video.srcObject = mediaStream;
          video.play().catch(() => {});
          state.ready = true;
          setStatus("Browser webcam active (live feed)", "live");
          state.timerId = window.setTimeout(captureAndSchedule, 80);
        })
        .catch((err) => {
          const msg = `Browser webcam error (${err.name || "Error"}): ${err.message || "Permission denied"}`;
          setStatus(msg, "err");
          if (state.lastError !== msg) {
            state.lastError = msg;
            setStateValue("error", msg);
          }
        });
    }
  }

  if (data && data.overlay) {
    drawOverlay(data.overlay);
  }

  return () => {
    if (!parentElement._dgState) return;
    const s = parentElement._dgState;
    s.disposed = true;
    s.ready = false;
    if (s.timerId !== null) {
      window.clearTimeout(s.timerId);
      s.timerId = null;
    }
    if (s.stream) {
      s.stream.getTracks().forEach((t) => t.stop());
      s.stream = null;
    }
    delete parentElement._dgState;
  };
}
"""

_COMPONENT_CACHE: Any = None


def get_browser_webcam_component() -> Any:
    """Returns a cached Streamlit v2 component callable for browser webcam capture."""
    global _COMPONENT_CACHE
    if _COMPONENT_CACHE is None:
        _COMPONENT_CACHE = st.components.v2.component(
            _COMPONENT_NAME,
            html=_HTML,
            css=_CSS,
            js=_JS,
        )
    return _COMPONENT_CACHE


def decode_data_url_to_bgr(data_url: Optional[str]) -> Optional[np.ndarray]:
    """Decodes a base64 image data URL (e.g. JPEG from HTML canvas) into a BGR numpy frame."""
    if not data_url or not isinstance(data_url, str) or "," not in data_url:
        return None
    try:
        _, encoded = data_url.split(",", 1)
        raw = base64.b64decode(encoded)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None
