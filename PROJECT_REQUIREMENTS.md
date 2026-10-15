# PROJECT_REQUIREMENTS.md — DriveGuard AI Requirements Specification

## 1. Project Overview & Scope
**DriveGuard AI** is a real-time, CPU-friendly edge computer vision application designed to monitor driver alertness, fatigue-related facial cues, and visible facial expressions from a standard webcam stream. The system estimates drowsiness through temporal landmark analysis (Eye Aspect Ratio, blink metrics, PERCLOS, Mouth Aspect Ratio for yawning, and head pose stability) and classifies facial expressions using a pretrained scikit-learn Random Forest model operating on MediaPipe facial blendshapes.

### Scope Inclusions:
- Single-driver facial tracking and bounding box localization.
- 478-point 3D facial landmark extraction and 52 facial blendshape coefficients using MediaPipe Face Landmarker.
- Real-time Eye Aspect Ratio (EAR) computation, blink event detection, and rolling PERCLOS (percentage of eye closure) calculation.
- Real-time Mouth Aspect Ratio (MAR) and sustained yawning event detection.
- Facial expression inference with 7 emotion classes (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) using verified 52 blendshape inputs.
- Temporal smoothing and uncertainty thresholding for expression classification.
- Transparent rule-based fatigue state machine with states: `ALERT`, `POSSIBLE FATIGUE`, `HIGH DROWSINESS RISK`, and `INSUFFICIENT VISUAL DATA`.
- Advisory audiovisual alert system with configurable cooldowns and non-blocking audio generation.
- Real-time Streamlit dashboard with dark mode UI, video stream overlay, analytics metrics, and live telemetry.
- Comprehensive test suite with mocked inputs and integration tests.

### Scope Exclusions & Ethical Boundaries:
- **No Identity Recognition:** The system does not identify or authenticate drivers.
- **No Video Storage:** No raw webcam video or identifiable facial images are saved or transmitted off-device.
- **Non-Diagnostic:** The application strictly measures observable behavioral cues. It does not diagnose medical sleep disorders, psychological stress, or clinical emotional states. Facial expression is explicitly labeled as observable facial cueing, not internal mental state.
- **Advisory Only:** Alerts are advisory; the system does not interface with vehicle control systems.

---

## 2. Functional Requirements (FR)

### Module 1: Video Capture & Preprocessing
- **FR-001**: The system shall acquire video frames from a local webcam or synthetic test video at a configurable target frame rate (default: 15–30 FPS).
- **FR-002**: The system shall gracefully handle camera disconnections, resource contention, and missing video feeds without application crashes.
- **FR-003**: The system shall downscale or normalize frames to optimize inference latency on CPU architectures while retaining landmark precision.

### Module 2: Facial Geometry & Landmark Extraction
- **FR-004**: The system shall detect faces and track 478 3D facial landmarks using the MediaPipe Face Landmarker task model (`face_landmarker.task`).
- **FR-005**: When multiple faces are present in the frame, the system shall monitor the primary face based on maximum bounding box area and spatial continuity, preventing jittery switching.
- **FR-006**: When no face is detected or tracking quality falls below confidence thresholds (0.5), the system shall flag status as `INSUFFICIENT VISUAL DATA`.
- **FR-007**: The system shall extract 52 normalized facial blendshape coefficients corresponding to canonical facial muscle activations.

### Module 3: Drowsiness & Fatigue Detection Engine
- **FR-008**: The system shall compute Eye Aspect Ratio (EAR) independently for left and right eyes using standard 6-point landmark geometry:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$
- **FR-009**: The system shall classify eye state as Open, Partially Closed, or Closed based on configurable and self-calibrated EAR thresholds.
- **FR-010**: The system shall differentiate momentary voluntary blinks (duration < 0.4s) from prolonged eye-closure episodes (microsleeps, duration $\ge$ 1.5s).
- **FR-011**: The system shall track cumulative blink frequency and blink rate per minute over a sliding temporal window.
- **FR-012**: The system shall compute rolling PERCLOS (% time eyes are closed over a configurable window of 30 to 60 seconds), properly excluding invalid/missing frames.
- **FR-013**: The system shall monitor head pitch/nodding using facial geometry to detect downward head tilt associated with microsleep episodes.
- **FR-014**: The system shall evaluate a deterministic rule-based fatigue state machine transitioning between `ALERT`, `POSSIBLE FATIGUE`, `HIGH DROWSINESS RISK`, and `INSUFFICIENT VISUAL DATA`.

### Module 4: Yawning Detection Engine
- **FR-015**: The system shall compute Mouth Aspect Ratio (MAR) using inner and outer lip landmarks.
- **FR-016**: The system shall identify yawning events when MAR exceeds the activation threshold for a sustained duration ($\ge 2.0$ seconds), rejecting brief conversational opening and closing.
- **FR-017**: The system shall track cumulative yawn count and yawn rate within a sliding window.

### Module 5: Facial Expression Classification
- **FR-018**: The system shall load the verified scikit-learn Random Forest model (`sklearn_model.joblib`) trained on 52 MediaPipe blendshape coefficients.
- **FR-019**: The model module shall support loading both from local disk (`models/sklearn_model.joblib`) and downloading from Hugging Face Hub (`Nonovogo/face-emotions2`).
- **FR-020**: The system shall format the 52 extracted blendshape coefficients into the exact expected feature schema matching `feature_names_in_`.
- **FR-021**: The system shall predict one of 7 emotion classes: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`, along with prediction confidence scores.
- **FR-022**: The system shall apply rolling-window temporal smoothing across predictions to prevent frame-to-frame flicker and label low-confidence outputs (< configurable threshold, default 0.40) as `Uncertain`.
- **FR-023**: Expression predictions shall remain completely isolated from the drowsiness engine logic to avoid false fatigue triggers based on emotion.

### Module 6: Alerts & Telemetry
- **FR-024**: The system shall trigger visual warnings on the dashboard when `HIGH DROWSINESS RISK` or prolonged eye closure is detected.
- **FR-025**: The system shall provide an optional audio buzzer/chime with non-blocking execution and configurable cooldown (default: 3.0s) to prevent audio stutter.
- **FR-026**: The system shall maintain an in-memory chronological event log of fatigue events, yawns, and state changes with timestamps.

### Module 7: User Interface & Dashboard
- **FR-027**: The Streamlit dashboard shall display a live video feed with optional landmark and bounding box overlays.
- **FR-028**: The dashboard shall present real-time telemetry: EAR, MAR, PERCLOS %, Fatigue State, Expression, Blink Count, Yawn Count, and FPS.
- **FR-029**: The dashboard shall render interactive time-series plots for EAR and PERCLOS trends.
- **FR-030**: The dashboard sidebar shall provide interactive sliders and toggles for EAR threshold, eye closure duration, alert cooldown, and camera selection.

---

## 3. Non-Functional Requirements (NFR)

- **NFR-001 (Performance & Latency):** Video processing and inference shall achieve $\ge 15$ FPS on a standard quad-core CPU laptop with an end-to-end processing latency $\le 70$ ms per frame.
- **NFR-002 (Resource Efficiency):** Memory usage shall remain stable under 800 MB RAM during continuous 1-hour operation without memory leaks.
- **NFR-003 (Reliability & Resilience):** The application shall recover gracefully from temporary webcam disconnects or face tracking loss without terminating the process.
- **NFR-004 (Privacy & Offline Operation):** The application shall execute completely offline once models are downloaded locally, sending zero network telemetry.
- **NFR-005 (Modularity & Maintainability):** Core detection engines, vision calculations, model inference, and UI shall be partitioned into cleanly decoupled Python packages with strict type hints and docstrings.
- **NFR-006 (Portability):** The codebase shall execute across Windows 10/11 and standard Linux distributions (Ubuntu 22.04+) running Python 3.11+.
- **NFR-007 (Auditability & Testability):** Core logic (EAR/MAR math, state machines, smoothing filters, model loaders) shall have 100% unit-testable interfaces with zero dependence on a physical camera.

---

## 4. User Workflows

### Primary Monitoring Workflow:
1. **Startup:** Operator launches the dashboard (`streamlit run app.py`).
2. **Device Setup:** Dashboard initializes local models (`face_landmarker.task`, `sklearn_model.joblib`) and connects to the webcam.
3. **Calibration:** The driver looks straight ahead for 3–5 seconds to calibrate baseline EAR and head posture.
4. **Active Monitoring:** System tracks face, computes EAR/MAR/PERCLOS in real time, classifies expressions, updates rolling plots, and displays status badges.
5. **Alert Triggering:** If the driver closes eyes for $> 1.5$s or PERCLOS exceeds 0.20, system transitions to `HIGH DROWSINESS RISK` and activates advisory visual/audible alarms.
6. **Session Teardown:** Driver toggles monitoring off; camera is cleanly released and session statistics are summarized.

---

## 5. Acceptance Criteria

| ID | Criteria | Verification Method |
|---|---|---|
| **AC-001** | MediaPipe FaceLandmarker initializes without internet using local file `models/face_landmarker.task`. | Unit test / Headless init test |
| **AC-002** | `Nonovogo/face-emotions2` (`sklearn_model.joblib`) loads locally and outputs predictions for 52 blendshape inputs. | Unit test verifying shape and classes |
| **AC-003** | EAR formula correctly calculates aspect ratio for synthetic 6-point eyes. | Unit test with geometric test fixtures |
| **AC-004** | Eye closures $\ge 1.5$s trigger prolonged closure events. | Unit test with simulated frame timestamps |
| **AC-005** | PERCLOS computes valid percentages over sliding windows. | Unit test with known open/closed sequences |
| **AC-006** | Yawn detector identifies openings $\ge 2.0$s and rejects < 0.5s speech. | Unit test with simulated MAR sequences |
| **AC-007** | Streamlit UI renders video and metrics without crashing. | Integration test / script execution |
| **AC-008** | Offline operation verified with network disabled. | Runtime verification with local models |

---

## 6. Known Limitations
- Extreme low-light conditions may degrade landmark detection confidence.
- Heavy tint sunglasses obstruct eye landmark detection; the system flags this as `INSUFFICIENT VISUAL DATA`.
- The facial expression classifier was trained on FER-2013 blendshapes (validation accuracy ~51.4%), serving as an experimental indicator rather than an emotional diagnosis.
- WebRTC camera streaming in remote browsers requires appropriate STUN/TURN configuration; local OpenCV camera capture is the primary supported mode.
