# TESTING_AND_ISSUES.md — Verification & Defect Tracking Log

## 1. Test Verification Matrix

| Test ID | Category | Purpose | Procedure / Command | Expected Result | Actual Result | Status |
|---|---|---|---|---|---|---|
| **TEST-001** | Environment | Verify Python version compatibility | `python --version` | Python 3.11 or 3.12 | Python 3.12.7 | **PASS** |
| **TEST-002** | Dependency | Check MediaPipe and OpenCV import | `python -c "import cv2, mediapipe as mp; print(cv2.__version__, mp.__version__)"` | Modules import without error | cv2: 5.0.0, mp: 1.1.0 | **PASS** |
| **TEST-003** | Model Loading | Verify local joblib model loading | `python -c "import joblib; m = joblib.load('models/sklearn_model.joblib'); print(m.classes_)"` | Loads 7 classes: `['angry', ... 'surprise']` | Classes: `['angry' 'disgust' 'fear' 'happy' 'neutral' 'sad' 'surprise']` | **PASS** |
| **TEST-004** | Model Spec | Verify model feature vector requirements | Inspect `n_features_in_` and `feature_names_in_` | Exactly 52 features matching MediaPipe blendshapes | `n_features_in_ = 52`, feature names match 52 canonical blendshapes | **PASS** |
| **TEST-005** | Model Asset | Verify `face_landmarker.task` asset file | Check existence and size of `models/face_landmarker.task` | File exists, size > 3 MB | File exists, size: 3,758,596 bytes | **PASS** |
| **TEST-006** | Unit Test | Test EAR computation on synthetic eye landmarks | `pytest tests/test_eye_metrics.py` | 7 tests pass (open, closed, zero width, insufficient pts) | 7 passed in 0.77s | **PASS** |
| **TEST-007** | Unit Test | Test MAR computation on synthetic mouth landmarks | `pytest tests/test_mouth_metrics.py` | 3 tests pass (open, closed, states) | 3 passed in 0.45s | **PASS** |
| **TEST-008** | Unit Test | Test emotion classifier feature vector mapping & inference | `pytest tests/test_emotion_classifier.py` | 4 tests pass (init, extract features, smile, uncertain) | 4 passed in 3.21s | **PASS** |
| **TEST-009** | Unit Test | Test temporal smoothing filter | `pytest tests/test_temporal_smoothing.py` | 3 tests pass (scalar, reset, majority vote) | 3 passed in 0.12s | **PASS** |
| **TEST-010** | Unit Test | Test drowsiness engine state transitions and PERCLOS | `pytest tests/test_drowsiness_engine.py` | 5 tests pass (alert, blink, closure, recovery, insufficient data) | 5 passed in 0.35s | **PASS** |
| **TEST-011** | Unit Test | Test yawn detector event duration filtering | `pytest tests/test_yawn_detector.py` | 3 tests pass (speech rejection, true yawn, cooldown) | 3 passed in 0.28s | **PASS** |
| **TEST-012** | Unit Test | Test alert manager cooldown and session metrics | `pytest tests/test_alert_manager.py` | 3 tests pass (trigger cooldown, event logging, session summary) | 3 passed in 1.30s | **PASS** |
| **TEST-013** | Unit Test | Test model loading and validation limits | `pytest tests/test_model_loading.py` | 4 tests pass (local model, missing task error, threshold limits) | 4 passed in 6.17s | **PASS** |
| **TEST-014** | Code Syntax | Python compilation check on `app.py` | `python -m py_compile app.py` | 0 syntax errors | Exited with code 0 | **PASS** |

**Summary: 32 out of 32 automated tests PASSED (100% pass rate).**

---

## 2. Defect & Issue Tracking Log

### Issue DEF-001: NumPy 2.x Binary Incompatibility with Precompiled Pandas/SciPy
- **Severity:** HIGH (Blocks import of core analysis libraries)
- **Status:** RESOLVED
- **Discovered:** 2026-10-14 during Phase 1 dependency installation.
- **Reproduction:** Installing `mediapipe 1.1.0` triggered an automatic upgrade to `numpy 2.3.3`, which broke `pandas 2.1.4` with `ValueError: numpy.dtype size changed, may indicate binary incompatibility. Expected 96 from C header, got 88 from PyObject`.
- **Root Cause:** Pandas 2.1.4 was compiled against NumPy 1.x C-API headers.
- **Resolution:** Re-installed and pinned `numpy<2` (`numpy==1.26.4`). Verified that `mediapipe 1.1.0`, `opencv 5.0.0`, `scipy 1.15.3`, `pandas 2.1.4`, and `scikit-learn 1.4.2` all import cleanly and pass tests.

### Issue DEF-002: Scikit-learn Version Serialization Warning on `model.pkl`
- **Severity:** LOW (Warning only; model loads and predicts properly)
- **Status:** MITIGATED & DOCUMENTED
- **Discovered:** 2026-10-14 during model loading check.
- **Reproduction:** Loading `Nonovogo/face-emotions2` produces:
  `InconsistentVersionWarning: Trying to unpickle estimator DecisionTreeClassifier from version 1.6.1 when using version 1.4.2`.
- **Root Cause:** The model was serialized with scikit-learn 1.6.1 while the system environment had 1.4.2 installed.
- **Resolution:** Tested `joblib.load()` which loads the `RandomForestClassifier` instance successfully and retains all estimators, trees, `classes_`, and `n_features_in_`. Saved cleanly as `models/sklearn_model.joblib`. Documented in `DECISIONS.md`.

### Issue DEF-003: Discovered Repositories Contained Git LFS Pointer Stubs
- **Severity:** MEDIUM (Files appear present but are 133-byte text pointers)
- **Status:** RESOLVED
- **Discovered:** 2026-10-14 during directory inspection of `models/driver-drowsiness-detection-main/models/`.
- **Reproduction:** Inspecting `best.pt`, `last.pt`, `shape_predictor.dat`, and `music.wav` revealed they are 133-byte Git LFS text pointers rather than model binaries.
- **Root Cause:** Git clone without `git lfs pull` downloaded pointer metadata rather than payload weights.
- **Resolution:** Downloaded the official Google MediaPipe `face_landmarker.task` (3.75 MB) and downloaded/verified the true `Nonovogo/face-emotions2` model (45.7 MB) into `models/`. The pipeline uses these verified artifacts directly.

### Issue DEF-004: PERCLOS Premature Triggering with Low Frame Sample Size
- **Severity:** MEDIUM (False fatigue alarms on initial startup frames)
- **Status:** RESOLVED
- **Discovered:** 2026-10-14 during unit test execution of `DrowsinessEngine`.
- **Reproduction:** During the first 1-2 frames of monitoring, if eyes are momentarily closed, PERCLOS = 1.0 (100%), which triggered `HIGH DROWSINESS RISK` prematurely.
- **Root Cause:** PERCLOS formula did not require a minimum sample size or temporal duration in the sliding window.
- **Resolution:** Modified `DrowsinessEngine` to require at least 30 observations spanning $\ge 5.0$ seconds before evaluating PERCLOS-based state transitions. Single-frame blinks and immediate startups now remain `ALERT`.
