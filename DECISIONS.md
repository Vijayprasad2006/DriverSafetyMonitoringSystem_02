# DECISIONS.md — Architecture & Engineering Decision Record

## ADR-001: Model Discovery & Verification for Emotion Recognition
- **Date:** 2026-10-14
- **Status:** ACCEPTED
- **Context:**
  The project requires integrating the Hugging Face expression model from `Nonovogo/face-emotions2`. Initial instructions referenced loading `sklearn_model.joblib`. Upon inspecting the remote repository via `HfApi` and inspecting its `README.md` and `model.pkl` artifact, we discovered:
  1. The actual repository contains `.gitattributes`, `README.md`, and `model.pkl`.
  2. The model was trained on the FER-2013 dataset using **52 MediaPipe Face Landmarker Blendshapes** as input features (not raw pixels or facial image crops).
  3. The classifier is a `RandomForestClassifier` (200 estimators, `class_weight='balanced'`) with `n_features_in_ = 52` and feature names matching the canonical MediaPipe blendshape coefficients:
     `['_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight']`.
  4. The 7 classes are: `['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']`.
- **Decision:**
  Save a local verified copy at `models/sklearn_model.joblib` to satisfy both the local file path requirement and support offline execution. Also support downloading `Nonovogo/face-emotions2` via `hf_hub_download` if the local file is ever missing.
  Pass the 52 normalized blendshape scores directly extracted by MediaPipe's FaceLandmarker into the classifier.
- **Consequences:**
  Eliminates the need for a secondary heavy image-based emotion CNN (like ResNet or MobileNet). It is extremely CPU-efficient since the blendshapes are already computed by MediaPipe in the landmark pass!

---

## ADR-002: Dependency Management & Binary Compatibility
- **Date:** 2026-10-14
- **Status:** ACCEPTED
- **Context:**
  The host environment is Windows 11 with Python 3.12.7. When `mediapipe 1.1.0` was installed, pip upgraded `numpy` to `2.3.3`. This broke `pandas 2.1.4` with:
  `ValueError: numpy.dtype size changed, may indicate binary incompatibility`.
  `scipy 1.15.3` also warned that it required `numpy < 2.5.0`.
- **Decision:**
  Explicitly pin `numpy<2` (specifically `numpy==1.26.4`).
  We verified via runtime import that `mediapipe 1.1.0`, `opencv-python / opencv-contrib-python`, `pandas`, `scipy`, and `scikit-learn` all function cohesively under `numpy 1.26.4`.
- **Consequences:**
  Ensures stability across pandas analytics, OpenCV frame conversions, and scikit-learn matrix predictions without C-extension ABI crashes.

---

## ADR-003: MediaPipe Vision Tasks API vs Legacy Solutions API
- **Date:** 2026-10-14
- **Status:** ACCEPTED
- **Context:**
  In `mediapipe 1.1.0` on Python 3.12, `mediapipe.solutions` has been deprecated/removed in favor of `mediapipe.tasks.python.vision`.
  The required model bundle is `face_landmarker.task`.
- **Decision:**
  Use `mediapipe.tasks.python.vision.FaceLandmarker` initialized with `BaseOptions(model_asset_path="models/face_landmarker.task")`.
  Configure `output_face_blendshapes=True` and `running_mode=RunningMode.VIDEO` (or `IMAGE` mode for static frame testing).
  Download the official Google MediaPipe `face_landmarker.task` into `models/face_landmarker.task` so that internet access is never required at runtime.
- **Consequences:**
  Provides native 478 3D landmarks and the 52 blendshape coefficients directly in each inference pass, perfectly feeding into both the geometry calculators (EAR, MAR, head pose) and the emotion classifier.

---

## ADR-004: Decoupling Drowsiness Estimation from Emotion Classification
- **Date:** 2026-10-14
- **Status:** ACCEPTED
- **Context:**
  A common design flaw in multi-task monitoring systems is fusing facial emotion predictions directly into fatigue risk (e.g., treating a "sad" or "neutral" face as tired).
- **Decision:**
  Completely decouple the Drowsiness Detection Engine from the Facial Expression Classifier.
  The Drowsiness Engine relies exclusively on physiological fatigue indicators:
  1. Eye Aspect Ratio (EAR) & sustained eye closure duration.
  2. Rolling PERCLOS (% of time eyes are closed over 30s-60s window).
  3. Blink rate and micro-sleep events.
  4. Mouth Aspect Ratio (MAR) & sustained yawn events.
  5. Head tilt / nodding.
  The Facial Expression Classifier displays observable expressions for situational awareness, explicitly qualified with confidence metrics and marked as "experimental cueing" rather than internal driver emotion.
- **Consequences:**
  Prevents false safety alarms caused by facial expressions. Maintains high specificity for fatigue detection.

---

## ADR-005: Temporal State Machine & Hysteresis for Fatigue Alerts
- **Date:** 2026-10-14
- **Status:** ACCEPTED
- **Context:**
  Single-frame EAR drops (such as normal blinks lasting 100–300ms) must never trigger fatigue alarms. Rapid toggling between states causes user annoyance and alarm fatigue.
- **Decision:**
  Implement a temporal state machine with hysteresis:
  - Normal blink: Eye closure duration < 0.4 seconds $\rightarrow$ register blink, state remains `ALERT`.
  - Drowsiness warning: Eye closure duration $\ge 1.0$s and $< 1.5$s $\rightarrow$ `POSSIBLE FATIGUE`.
  - Critical alarm: Eye closure duration $\ge 1.5$s OR rolling PERCLOS $\ge 0.20$ $\rightarrow$ `HIGH DROWSINESS RISK`.
  - Alert Cooldown: Visual/audio alerts have a configurable minimum re-trigger cooldown (default: 3.0s).
  - Recovery Hysteresis: Transitioning from `HIGH DROWSINESS RISK` back to `ALERT` requires at least 15 consecutive frames (or 0.5s) of open eyes.
- **Consequences:**
  Eliminates flicker and produces clean, clinically grounded fatigue transitions.

---

## ADR-006: Audio Alerts Architecture with Non-Blocking Graceful Fallback
- **Date:** 2026-10-14
- **Status:** ACCEPTED
- **Context:**
  Audio playback can block the video processing thread, causing video stutter. Furthermore, headless servers or machines without sound cards crash when audio libraries fail to initialize.
- **Decision:**
  Implement a dedicated `AlertManager` class that executes sound playback asynchronously in a background thread or process with a non-blocking queue.
  On Windows, utilize `winsound` or synthetic sound generation with fallback to visual-only mode when audio drivers are missing.
- **Consequences:**
  Maintains smooth 20+ FPS video processing even while alarms are sounding.
