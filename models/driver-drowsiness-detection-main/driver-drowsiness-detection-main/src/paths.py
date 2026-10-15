"""Central path resolution so every entry point agrees on where assets live."""
import os

# src/ lives one level below the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MUSIC_DIR = os.path.join(BASE_DIR, "music")

SHAPE_PREDICTOR = os.path.join(MODELS_DIR, "shape_predictor.dat")
MUSIC_WAV = os.path.join(MUSIC_DIR, "music.wav")
YOLO_MODEL = os.path.join(MODELS_DIR, "last.pt")
