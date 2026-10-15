"""Emotion classification module using MediaPipe face blendshapes and scikit-learn RandomForest."""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from src.models.model_loader import load_emotion_model
from src.utils.logging_config import setup_logger

logger = setup_logger("EmotionClassifier")

# The canonical 52 blendshapes expected by Nonovogo/face-emotions2
CANONICAL_BLENDSHAPE_NAMES: List[str] = [
    '_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft',
    'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
    'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight',
    'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
    'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight',
    'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
    'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft',
    'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft',
    'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker',
    'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower',
    'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft',
    'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight',
    'noseSneerLeft', 'noseSneerRight'
]


class EmotionClassifier:
    """Wrapper for the pretrained FER-2013 blendshape emotion classifier."""

    def __init__(
        self,
        model_path: str = "models/sklearn_model.joblib",
        confidence_threshold: float = 0.40,
        model_instance: Optional[Any] = None
    ):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold

        if model_instance is not None:
            self.model = model_instance
        else:
            self.model = load_emotion_model(local_path=model_path)

        # Inspect classes and feature requirements
        self.classes: List[str] = list(getattr(self.model, "classes_", [
            "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"
        ]))
        self.n_features: int = getattr(self.model, "n_features_in_", 52)
        
        feature_names = getattr(self.model, "feature_names_in_", None)
        if feature_names is not None:
            self.feature_names = list(feature_names)
        else:
            self.feature_names = CANONICAL_BLENDSHAPE_NAMES

        logger.info(
            f"Initialized EmotionClassifier: {len(self.classes)} classes ({self.classes}), "
            f"{self.n_features} input features."
        )

    def extract_features(self, blendshapes: Dict[str, float]) -> Any:
        """
        Converts a MediaPipe blendshape dictionary into an ordered DataFrame with valid feature names.
        """
        import pandas as pd
        if not isinstance(blendshapes, dict):
            return pd.DataFrame([[0.0] * self.n_features], columns=self.feature_names, dtype=np.float32)

        feature_vector = []
        for name in self.feature_names:
            score = blendshapes.get(name, 0.0)
            val = max(0.0, min(1.0, float(score)))
            feature_vector.append(val)

        return pd.DataFrame([feature_vector], columns=self.feature_names, dtype=np.float32)

    def predict(
        self,
        blendshapes: Union[Dict[str, float], np.ndarray]
    ) -> Dict[str, Any]:
        """
        Predicts the facial expression from blendshape scores.
        
        Returns:
            Dict containing:
                'emotion': str (e.g. 'happy', 'neutral', 'Uncertain')
                'raw_emotion': str (highest probability emotion before thresholding)
                'confidence': float (confidence of prediction, 0.0 - 1.0)
                'probabilities': Dict[str, float] (distribution across all 7 emotions)
                'is_confident': bool
        """
        if blendshapes is None:
            return {
                "emotion": "Uncertain",
                "raw_emotion": "Unknown",
                "confidence": 0.0,
                "probabilities": {c: 0.0 for c in self.classes},
                "is_confident": False
            }

        if isinstance(blendshapes, dict):
            X = self.extract_features(blendshapes)
        elif isinstance(blendshapes, np.ndarray):
            X = blendshapes.reshape(1, -1) if blendshapes.ndim == 1 else blendshapes
        else:
            X = np.zeros((1, self.n_features), dtype=np.float32)

        try:
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(X)[0]
                best_idx = int(np.argmax(probs))
                best_class = str(self.classes[best_idx])
                confidence = float(probs[best_idx])
                prob_dict = {str(c): round(float(p), 4) for c, p in zip(self.classes, probs)}
            else:
                pred = self.model.predict(X)[0]
                best_class = str(pred)
                confidence = 1.0
                prob_dict = {best_class: 1.0}

            is_confident = confidence >= self.confidence_threshold
            display_emotion = best_class if is_confident else "Uncertain"

            return {
                "emotion": display_emotion,
                "raw_emotion": best_class,
                "confidence": round(confidence, 4),
                "probabilities": prob_dict,
                "is_confident": is_confident
            }

        except Exception as e:
            logger.error(f"Inference error in EmotionClassifier: {e}")
            return {
                "emotion": "Uncertain",
                "raw_emotion": "Error",
                "confidence": 0.0,
                "probabilities": {c: 0.0 for c in self.classes},
                "is_confident": False
            }
