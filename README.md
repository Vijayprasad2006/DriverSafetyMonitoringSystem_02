# 🚗 DriveGuard AI — Real-Time Drowsiness Detection, Facial Expression Recognition & Fatigue Monitoring

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-1.1.0-007acc.svg)](https://developers.google.com/mediapipe)

**DriveGuard AI** is a real-time, CPU-optimized edge computer vision system that monitors driver alertness, fatigue-related facial cues, and visible facial expressions from a standard webcam. It uses Google MediaPipe Face Landmarker for 478 3D landmarks and 52 facial blendshape coefficients, combined with an actual pretrained scikit-learn Random Forest classifier trained on FER-2013 blendshapes.

---

## 📋 Features

- 👁️ **Eye Aspect Ratio (EAR) & Eye State:** Continuous 6-point EAR calculation with Open, Partially Closed, and Closed classification.
- ⏱️ **Temporal Fatigue Analysis:** Prolonged eye-closure detection (microsleeps $\ge 1.5$s) vs. natural blinks ($< 0.4$s).
- 📉 **Rolling PERCLOS:** Proportion of valid observations where eyes are closed over a 30-to-60-second sliding window.
- 😮 **Sustained Yawn Detection:** Mouth Aspect Ratio (MAR) with temporal duration filtering ($\ge 1.8$s) to filter conversational speech.
- 🙇 **Head Nodding Tracking:** Pitch/yaw/roll head pose estimation via Perspective-n-Point (`cv2.solvePnP`).
- 😊 **Facial Expression Recognition:** Pretrained Random Forest classifier (`Nonovogo/face-emotions2`) predicting 7 classes (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) using 52 canonical MediaPipe blendshape muscle scores.
- 🛡️ **Temporal Smoothing:** Majority-vote window filter to eliminate frame-to-frame prediction flicker and label low-confidence outputs as `Uncertain`.
- 🚨 **Advisory Audiovisual Alerts:** Multi-tier advisory alarm system (`ALERT`, `POSSIBLE FATIGUE`, `HIGH DROWSINESS RISK`) with non-blocking audio and cooldown enforcement.
- 📊 **Streamlit Dark Dashboard:** Real-time video overlay HUD, KPI cards, interactive rolling EAR/PERCLOS plots, and downloadable CSV event history.

---

## 📁 Project Architecture

```
DriveGuard-AI/
├── app.py                     # Streamlit real-time dashboard entry point
├── requirements.txt           # Pinned dependencies
├── README.md                  # Comprehensive setup & user guide
├── config/
│   └── settings.yaml          # Configurable thresholds and engine parameters
├── models/
│   ├── face_landmarker.task   # MediaPipe Face Landmarker Task bundle (3.75 MB)
│   └── sklearn_model.joblib   # Random Forest emotion classifier (45.7 MB)
├── src/
│   ├── camera/
│   │   └── webcam.py          # OpenCV video capture abstraction with dynamic FPS
│   ├── vision/
│   │   ├── face_landmarks.py  # MediaPipe Tasks Vision wrapper
│   │   ├── eye_metrics.py     # 6-point EAR calculation and eye state
│   │   ├── mouth_metrics.py   # MAR calculation and mouth state
│   │   └── head_pose.py       # 3D head pose and pitch estimation
│   ├── models/
│   │   ├── model_loader.py    # Local & Hugging Face Hub model loader
│   │   └── emotion_classifier.py # 52-blendshape feature extractor & predictor
│   ├── detection/
│   │   ├── drowsiness_engine.py # Temporal fatigue state machine & PERCLOS
│   │   ├── yawn_detector.py   # Yawn duration filter & frequency counter
│   │   └── temporal_smoothing.py # Rolling window smoothers
│   ├── alerts/
│   │   └── alert_manager.py   # Non-blocking audio & visual alert manager
│   ├── analytics/
│   │   ├── event_logger.py    # Chronological monitoring event logger
│   │   └── session_metrics.py # Aggregated session KPI metrics
│   └── utils/
│       ├── validation.py      # Numeric and blendshape validation
│       └── logging_config.py  # Structured logger
└── tests/
    ├── test_eye_metrics.py
    ├── test_mouth_metrics.py
    ├── test_drowsiness_engine.py
    ├── test_yawn_detector.py
    ├── test_emotion_classifier.py
    ├── test_temporal_smoothing.py
    ├── test_alert_manager.py
    └── test_model_loading.py
```

---

## 🚀 Setup & Execution

### Windows (PowerShell)

```powershell
# 1. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Run automated test suite
python -m pytest tests/ -v

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

### Linux / macOS (Bash)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Run automated tests
python -m pytest tests/ -v

# 4. Launch dashboard
streamlit run app.py
```

### Docker (portable setup)

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) on Windows or macOS, or Docker Engine with the Compose plugin on Linux. From the project root:

```bash
# Build and start the dashboard
docker compose up --build
```

Open <http://localhost:8501>. To run it in the background, use `docker compose up --build -d`; stop it with `docker compose down`.

To build and run the image without Compose:

```bash
docker build -t driveguard-ai:local .
docker run --rm -p 8501:8501 driveguard-ai:local
```

To take a built image to a machine without the source code, export it on the build machine and load it on the target machine:

```bash
docker save -o driveguard-ai.tar driveguard-ai:local
# Copy driveguard-ai.tar to the target machine, then:
docker load -i driveguard-ai.tar
docker run --rm -p 8501:8501 driveguard-ai:local
```

The dashboard itself is portable, including the included models. A physical webcam is different: Docker Desktop on Windows and macOS does not reliably expose host webcams to Linux containers. In those environments the app automatically falls back to its synthetic camera feed; enable **Simulate camera test feed** in the sidebar if needed. On Linux, add the following under the `driveguard` service in `docker-compose.yml` to pass through the first webcam:

```yaml
devices:
  - /dev/video0:/dev/video0
```

---

## 🧠 Model Integration Report

### 1. MediaPipe Face Landmarker
- **Artifact:** `models/face_landmarker.task` (Official Google MediaPipe model bundle, 3.75 MB).
- **Execution Mode:** CPU with XNNPACK acceleration.
- **Outputs:**
  - 478 3D Normalized Landmarks ($x, y, z \in [0.0, 1.0]$).
  - 52 Facial Blendshape Coefficients representing individual muscle movements (e.g. `eyeBlinkLeft`, `mouthSmileLeft`, `jawOpen`).

### 2. Facial Expression Classifier (`Nonovogo/face-emotions2`)
- **Artifact:** `models/sklearn_model.joblib` (45.7 MB).
- **Algorithm:** Scikit-learn `RandomForestClassifier` with 200 estimators.
- **Input Representation:** 52-dimensional vector matching the exact 52 canonical MediaPipe blendshape coefficients.
- **Classes (7):** `['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']`.
- **Benchmark:** Trained on FER-2013 blendshapes (Validation accuracy ~51.4%, significantly outperforming random baseline 14.3%).
- **Separation of Concerns:** The emotion classifier runs independently and **never** influences the drowsiness alert triggers.

---

## ⚙️ Configuration & Thresholds (`config/settings.yaml`)

| Parameter | Default | Meaning |
|---|---|---|
| `drowsiness.ear_threshold` | 0.22 | Eye closure threshold (calculated via EAR) |
| `drowsiness.prolonged_closure_seconds` | 1.5s | Time threshold to trigger critical microsleep alarm |
| `drowsiness.perclos_critical_threshold` | 0.20 | 20% eye closure in rolling window triggers critical alert |
| `yawning.mar_threshold` | 0.65 | Mouth opening threshold for yawning |
| `yawning.yawn_duration_seconds` | 1.8s | Minimum sustained mouth opening to count as a yawn |
| `emotion.confidence_threshold` | 0.35 | Predictions below this confidence are flagged as `Uncertain` |
| `alerts.cooldown_seconds` | 3.0s | Minimum re-trigger cooldown for audio buzzer |

---

## 🔒 Privacy, Safety & Ethical Boundaries

1. **Local Edge Processing:** All image processing and model inference execute strictly on-device. No images, video frames, or landmarks are transmitted to any cloud or external network.
2. **Zero Video Storage:** DriveGuard AI does not record or store raw webcam footage.
3. **No Identity Recognition:** Facial geometry is analyzed for deformation only; no biometric identity recognition is performed.
4. **Advisory Assistance Only:** The system provides situational alertness awareness and cannot safely control a motor vehicle.
5. **Non-Diagnostic:** Observable facial expressions do not constitute a medical or psychological diagnosis.

---

## 🛠️ Troubleshooting

- **Camera in Use / Cannot Open Device:**
  - Ensure other applications (Zoom, Teams, browser) are not accessing the camera.
  - In `app.py` sidebar, try changing "Camera Device Index" to `1` or enable the "Simulate camera test feed" checkbox.
- **NumPy / Pandas Incompatibility:**
  - Ensure `numpy<2` (`numpy==1.26.4`) is installed to preserve compatibility with Pandas and SciPy:
    ```bash
    pip install "numpy==1.26.4"
    ```
- **Headless Environment (No Sound Device):**
  - Audio playback uses asynchronous daemon workers with graceful exception trapping, ensuring smooth video playback even on servers without sound cards.
