---
title: Driver Drowsiness Detection
emoji: 🚗
colorFrom: red
colorTo: yellow
sdk: gradio
app_file: app_gradio.py
pinned: false
---

# 🚗 Driver Drowsiness Detection

Real-time driver fatigue monitoring from a webcam. It watches the driver's face
and raises a visual + audible alarm on signs of drowsiness, combining **four**
independent signals rather than relying on eye closure alone:

| Signal | What it measures | Method |
|--------|------------------|--------|
| 👁️ **Eye closure** | Eyes shut for too long (microsleep) | Eye Aspect Ratio (EAR) from facial landmarks, time-based trigger |
| 😮 **Yawning** | Prolonged wide mouth opening | Mouth Aspect Ratio (MAR) |
| 🙇 **Head-nod** | Head dropping forward | Nose→chin gap ÷ inter-ocular distance, **self-calibrating** |
| 📉 **PERCLOS** | % of time eyes are closed over a rolling window | Industry-standard fatigue metric |

There are two detector back-ends, and they can be **fused**:

- **dlib landmark** back-end (default) — lightweight, CPU-friendly; provides EAR,
  MAR (yawn) and head-nod. Powers the Streamlit web app and the desktop script.
- **YOLO** back-end — uses the trained model in `models/last.pt`
  (`open` / `close` eye classes); robust to glasses, head pose and low light.
- **Fusion** (optional, in `app.py`) — combines both for the eye-closure
  decision (`or` = more sensitive, `and` = fewer false alarms) and, crucially,
  lets **YOLO keep detecting microsleeps even in frames where dlib loses the
  face**. Enable it under *🔬 YOLO fusion* in the sidebar (slower — runs YOLO
  every frame).

---

## ✨ Features

- Streamlit web UI with live video, status badge (`AWAKE / FATIGUE / DROWSY / NO FACE`),
  and live metrics (EAR, MAR, head-drop %, PERCLOS %, yawns, drowsy episodes, FPS).
- Full-screen flashing visual alarm + non-stuttering audio alarm that
  **escalates** (louder, faster flashing) the longer you stay drowsy, with
  graceful fallback if the machine has no audio device.
- Timestamped **drowsy-episode log** with CSV export.
- Optional **performance mode** (downscaled face detection) for weak CPUs.
- Per-user **EAR calibration** and a self-calibrating head-nod baseline.
- Adjustable sensitivity for every signal via the sidebar.
- Robust handling of "no face", camera-in-use, and lost-feed conditions.
- Colorblind-safe status palette (Okabe–Ito) with text **and** icon labels, so
  meaning never depends on colour alone.
- Shared, unit-tested detection library (`src/`) used by every entry point.
- Containerised (`Dockerfile`) and MIT-licensed.

---

## 📁 Project structure

```
EYE_DROWSINESS_DETECTION/
├── app.py                     # Streamlit web app — local/server webcam (main entry point)
├── app_webrtc.py              # Streamlit web app — browser camera, deployable
├── requirements.txt           # Pinned dependencies
├── packages.txt               # System libs for Streamlit Cloud (OpenCV)
├── src/                       # Shared detection library (single source of truth)
│   ├── paths.py               #   asset path resolution
│   ├── geometry.py            #   EAR / MAR / head-drop math (pure functions)
│   ├── landmarks.py           #   dlib detector + 68-point predictor wrapper
│   ├── alarm.py               #   non-stuttering audio alarm w/ fallback
│   └── detector.py            #   DrowsinessDetector — all fatigue logic
├── detection/
│   ├── prediction.py          # Desktop OpenCV-window app (dlib back-end)
│   └── detection.py           # Desktop OpenCV-window app (YOLO back-end)
├── models/
│   ├── shape_predictor.dat    # dlib 68-point landmark model
│   ├── last.pt / best.pt      # trained YOLO weights
├── music/
│   └── music.wav              # alarm sound
├── tests/
│   └── test_detector.py       # camera-free unit tests (7 tests)
└── Eye_detection.ipynb        # training / experimentation notebook
```

---

## 🔧 Installation

**Requirements:** Python 3.12–3.14, a webcam.

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. install pinned dependencies
pip install -r requirements.txt
```

> **Why `dlib-bin` and `pygame-ce`?**
> Plain `dlib` needs CMake + a C++ compiler and has no wheels for recent Python,
> and plain `pygame` lags new Python releases. `dlib-bin` (prebuilt dlib) and
> `pygame-ce` (maintained pygame fork) install cleanly on Python 3.12–3.14 and
> are **drop-in** — the code still imports `dlib` and `pygame`.

---

## ▶️ Usage

There are **two** web apps. Pick based on where the camera is:

| App | Camera source | Best for |
|-----|---------------|----------|
| `app.py` | the **server's** webcam (`cv2.VideoCapture`) | running locally / an in-car device on the same machine |
| `app_webrtc.py` | the **browser's** webcam (WebRTC) | sharing a link / cloud deployment / phones & laptops over the network |

### Local web app (recommended for local use)

```bash
streamlit run app.py
```

Then open <http://localhost:8501>. In the app:

1. (Optional but recommended) click **🎯 Calibrate EAR** and keep your eyes open for 3 s.
2. Click **▶ Start**. Sit upright for a few seconds so the head-nod baseline settles.
3. Adjust any sidebar sensitivity while it runs. Click **⏹ Stop** to release the camera.

### Browser-camera web app (deployable)

```bash
streamlit run app_webrtc.py
```

Click **START**, allow camera access when prompted, and sit upright for a few seconds.
Because frames are processed server-side and only the annotated video is sent back,
the alarm is drawn **onto the video** (a flashing red "WAKE UP!" overlay) so it reaches
any client. Enable *"Play alarm sound on server"* only when running locally.

### Desktop scripts (OpenCV window, press `q` to quit)

```bash
# dlib landmark back-end (all four signals)
python detection/prediction.py

# YOLO back-end (trained model)
python detection/detection.py
```

---

## ☁️ Deployment

`app_webrtc.py` is the correct entry point for cloud deployment (it uses the
**browser's** camera, not the server's). All cloud environments sit behind a
proxy/NAT that blocks direct WebRTC peer-to-peer; a TURN relay is required.
Hugging Face Spaces provides **free Cloudflare TURN** (10 GB/month) when you
add your HF token as a secret.

### Hugging Face Spaces — Gradio SDK (free, recommended)

`app_gradio.py` uses Gradio's HTTP-based webcam streaming — **no TURN server,
no Docker, completely free** on HF Spaces.

1. **Create a new Space** at <https://huggingface.co/new-space>:
   - SDK: **Gradio**
   - Hardware: CPU basic (Free)

2. **Push directly to the HF Space** (no GitHub needed):
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-hf-username>/<space-name>
   git push hf main
   ```
   HF reads `app_file: app_gradio.py` from this README's frontmatter and
   launches Gradio automatically.

3. No secrets or extra config needed — the app works out of the box.

> The alarm is rendered onto the video frame, so it reaches every viewer.
> Server-side audio is not used on deployment.

---

## 🎛️ Tuning

All thresholds are exposed in the Streamlit sidebar; the defaults live in
`src/detector.py` (`DetectorConfig`):

| Setting | Default | Meaning |
|---------|---------|---------|
| `ear_thresh` | 0.25 | Eyes count as "closed" below this EAR (calibration overrides it) |
| `alarm_seconds` | 1.5 | Eyes closed this long → alarm |
| `mar_thresh` | 0.60 | Mouth counts as "open" above this MAR |
| `yawn_seconds` | 1.2 | Mouth open this long → one yawn |
| `nod_sensitivity` | 0.18 | Fractional head drop below upright baseline → "head down" |
| `nod_seconds` | 1.2 | Head down this long → alarm |
| `perclos_window` | 30 s | Rolling window for PERCLOS |
| `perclos_thresh` | 0.20 | PERCLOS above this → fatigue/alarm |

The two most person-dependent settings are **`mar_thresh`** and
**`nod_sensitivity`** — tune those first if yawns/nods over- or under-trigger.

---

## 🧪 Testing

Camera-free unit tests drive the full state machine with synthetic faces:

```bash
python tests/test_detector.py
# or, if you have pytest:
python -m pytest tests/ -q
```

---

## 🩹 Troubleshooting

| Problem | Fix |
|---------|-----|
| `Could not open camera 0` | Close other apps using the webcam, or pick camera **1/2** in the sidebar. |
| Audio-disabled warning | The machine has no audio device — the visual alarm still works. |
| dlib/pygame won't install | Ensure you installed `dlib-bin` / `pygame-ce` (see `requirements.txt`), not plain `dlib`/`pygame`. |
| Head-nod false alarms | Sit upright for a few seconds after Start (baseline learning), or lower sensitivity. |
| Alarm too eager / too sleepy | Adjust the per-signal seconds/threshold sliders. |

---

## 📦 Model files

The app needs these binaries at runtime (they are **not** downloaded automatically):

- `models/shape_predictor.dat` — dlib 68-point landmark model (~100 MB)
- `models/last.pt` — trained YOLO weights (only for `detection/detection.py`)
- `music/music.wav` — alarm sound

They're large, so if you host the repo on GitHub consider tracking them with
[Git LFS](https://git-lfs.com) (`git lfs track "*.pt" "*.dat" "*.wav"`) to keep
the repo lean. They must still be present in the deployed checkout.

---

## ⚙️ How it works

- **EAR** — ratio of vertical to horizontal eye landmark distances; drops toward 0 as the eye closes.
- **MAR** — same idea for the mouth; rises when it opens wide (a yawn).
- **Head-drop** — vertical nose→chin distance normalized by eye spacing (so it's
  scale/distance-invariant). When the head tilts down the chin foreshortens toward
  the nose and the ratio falls below a continuously-learned upright baseline.
- **PERCLOS** — the fraction of recent frames with eyes closed; a widely used,
  research-backed measure of drowsiness.

An alarm fires on any *microsleep* event (eyes closed, head dropped, or high
PERCLOS); yawns and rising PERCLOS surface as an earlier, softer **FATIGUE** warning.

---

## 🐳 Docker

```bash
docker build -t drowsiness .
docker run -p 7860:7860 drowsiness
```

Then open <http://localhost:7860> and allow camera access. The container runs
the WebRTC app (browser camera), so it also works when deployed to a host.

---

## 📄 License

Released under the [MIT License](LICENSE).

---

## ⚠️ Disclaimer

This is a demonstration/educational project, **not** a certified safety device.
Do not rely on it as your sole safeguard against drowsy driving.

---

## ▶️ Quick Commands

### Setup (run once)

```bash
cd EYE_DROWSINESS_DETECTION
pip install -r requirements-local.txt
```

### Run locally

| What | Command |
|------|---------|
| **Main Streamlit app** (local webcam, recommended) | `streamlit run app.py` |
| **Gradio app** (browser camera, same as HF Space) | `python app_gradio.py` |
| **Desktop app — dlib** (OpenCV window, press `q` to quit) | `python detection/prediction.py` |
| **Desktop app — YOLO** (OpenCV window, press `q` to quit) | `python detection/detection.py` |
| **Run tests** | `python -m pytest tests/ -q` |

### Streamlit app (localhost:8501)

```bash
streamlit run app.py
```

### Gradio app (localhost:7860)

```bash
python app_gradio.py
```

### Desktop scripts (OpenCV window)

```bash
# dlib landmark back-end (EAR + MAR + head-nod + PERCLOS)
python detection/prediction.py

# YOLO back-end (trained eye model)
python detection/detection.py
```

### Tests

```bash
python -m pytest tests/ -q
```
