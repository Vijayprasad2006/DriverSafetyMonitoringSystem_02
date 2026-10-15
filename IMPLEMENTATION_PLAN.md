# IMPLEMENTATION_PLAN.md — DriveGuard AI Phased Roadmap

## 1. Engineering Roadmap Overview
This roadmap establishes the phased milestones for building, verifying, and deploying DriveGuard AI.

```mermaid
flowchart TD
    P1["Phase 1: Environment & Artifact Discovery [DONE]"] --> P2["Phase 2: Vision & Geometry Modules [DONE]"]
    P2 --> P3["Phase 3: Pretrained Emotion Classifier Integration [DONE]"]
    P3 --> P4["Phase 4: Drowsiness & Yawning Engines [DONE]"]
    P4 --> P5["Phase 5: Alert System & Session Analytics [DONE]"]
    P5 --> P6["Phase 6: Streamlit Real-Time Dashboard [DONE]"]
    P6 --> P7["Phase 7: End-to-End Testing & Verification [DONE]"]
    P7 --> P8["Phase 8: Project Handover & Checkpoint [IN PROGRESS]"]
```

---

## 2. Phases, Tasks & Verification Criteria

### Phase 1: Environment & Artifact Discovery [COMPLETED]
- [x] **Task 1.1**: Inspect existing workspace, directory structures, and existing model files.
- [x] **Task 1.2**: Discover and inspect Hugging Face repository `Nonovogo/face-emotions2`.
- [x] **Task 1.3**: Validate model artifact structure: verify `RandomForestClassifier`, 52 blendshape input features, 7 classes.
- [x] **Task 1.4**: Download and verify local model assets: `models/face_landmarker.task` and `models/sklearn_model.joblib`.
- [x] **Task 1.5**: Reconcile dependencies: pin `numpy==1.26.4` for OpenCV, Pandas, SciPy, and MediaPipe compatibility.
- [x] **Task 1.6**: Author governance documentation: `PROJECT_REQUIREMENTS.md`, `DECISIONS.md`, `IMPLEMENTATION_PLAN.md`, `TESTING_AND_ISSUES.md`, and `PROJECT_STATE.md`.
- *Exit Criteria Satisfied:* All model assets verified locally; governance docs established; Python imports verified.

### Phase 2: Vision & Geometry Modules [COMPLETED]
- [x] **Task 2.1**: Implement `src/vision/face_landmarks.py` using MediaPipe Tasks Vision (`FaceLandmarker`).
- [x] **Task 2.2**: Implement `src/vision/eye_metrics.py` (6-point EAR calculation and eye openness classification).
- [x] **Task 2.3**: Implement `src/vision/mouth_metrics.py` (Mouth Aspect Ratio calculation and yawning state).
- [x] **Task 2.4**: Implement `src/vision/head_pose.py` (Pitch/yaw/roll and head nodding via Perspective-n-Point).
- [x] **Task 2.5**: Write and execute unit tests `tests/test_eye_metrics.py` and `tests/test_mouth_metrics.py`.
- *Exit Criteria Satisfied:* 10/10 geometric unit tests passed.

### Phase 3: Pretrained Emotion Classifier Integration [COMPLETED]
- [x] **Task 3.1**: Implement `src/models/model_loader.py` supporting local loading and Hugging Face fallback.
- [x] **Task 3.2**: Implement `src/models/emotion_classifier.py` formatting 52 canonical blendshapes into verified feature matrix.
- [x] **Task 3.3**: Implement `src/detection/temporal_smoothing.py` for majority voting and signal smoothing.
- [x] **Task 3.4**: Write and execute unit tests `tests/test_emotion_classifier.py` and `tests/test_temporal_smoothing.py`.
- *Exit Criteria Satisfied:* 7/7 model and smoothing tests passed.

### Phase 4: Drowsiness & Yawning Detection Engines [COMPLETED]
- [x] **Task 4.1**: Implement `src/detection/drowsiness_engine.py` with temporal PERCLOS, blinks, and hysteresis.
- [x] **Task 4.2**: Implement `src/detection/yawn_detector.py` with speech rejection and cooldown logic.
- [x] **Task 4.3**: Write and execute unit tests `tests/test_drowsiness_engine.py` and `tests/test_yawn_detector.py`.
- *Exit Criteria Satisfied:* 8/8 detection tests passed.

### Phase 5: Alert System & Session Analytics [COMPLETED]
- [x] **Task 5.1**: Implement `src/alerts/alert_manager.py` with non-blocking audio and cooldown enforcement.
- [x] **Task 5.2**: Implement `src/analytics/event_logger.py` and `src/analytics/session_metrics.py`.
- [x] **Task 5.3**: Write and execute unit tests `tests/test_alert_manager.py`.
- *Exit Criteria Satisfied:* 3/3 alert and analytics tests passed.

### Phase 6: Camera Capture & Streamlit Real-Time Dashboard [COMPLETED]
- [x] **Task 6.1**: Implement `src/camera/webcam.py` with dynamic FPS measurement and safe resource cleanup.
- [x] **Task 6.2**: Implement `app.py` Streamlit dashboard with dark professional styling, video HUD, KPIs, charts, and settings.
- *Exit Criteria Satisfied:* `app.py` compiled cleanly with 0 syntax or import errors.

### Phase 7: End-to-End Testing & Verification [COMPLETED]
- [x] **Task 7.1**: Execute complete `pytest` test suite: 32/32 tests passed (100% success rate).
- [x] **Task 7.2**: Verify offline operation and configuration settings.
- *Exit Criteria Satisfied:* Complete test suite verified on host environment.

### Phase 8: Project Handover & Checkpoint [IN PROGRESS]
- [x] **Task 8.1**: Update `TESTING_AND_ISSUES.md`, `IMPLEMENTATION_PLAN.md`, and `PROJECT_STATE.md`.
- [x] **Task 8.2**: Create comprehensive `README.md` with Windows and Linux launch instructions.
- [x] **Task 8.3**: Author final handover checkpoint.
- *Exit Criteria Satisfied:* Repository in reproducible, documented, and resumable state.
