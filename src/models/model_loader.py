"""Model loader module for local and Hugging Face model artifacts."""

import os
from typing import Any, Optional
import joblib
from src.utils.logging_config import setup_logger

logger = setup_logger("ModelLoader")


def load_emotion_model(
    local_path: str = "models/sklearn_model.joblib",
    repo_id: str = "Nonovogo/face-emotions2",
    remote_filename: str = "model.pkl"
) -> Any:
    """
    Loads the scikit-learn emotion classifier model.
    Prioritizes local file if present; downloads from Hugging Face Hub if missing.
    
    Args:
        local_path: Path to local joblib or pkl file.
        repo_id: Hugging Face repo ID.
        remote_filename: Filename on Hugging Face repo.
        
    Returns:
        Loaded scikit-learn model object.
    """
    if os.path.exists(local_path):
        logger.info(f"Loading local emotion classifier from '{local_path}'...")
        try:
            model = joblib.load(local_path)
            logger.info("Local model loaded successfully.")
            return model
        except Exception as e:
            logger.warning(f"Failed to load local model '{local_path}': {e}. Attempting remote download.")

    # Fallback to Hugging Face Hub
    logger.info(f"Downloading model '{remote_filename}' from Hugging Face '{repo_id}'...")
    from huggingface_hub import hf_hub_download
    downloaded_path = hf_hub_download(repo_id=repo_id, filename=remote_filename)
    logger.info(f"Model downloaded to '{downloaded_path}'. Loading...")
    model = joblib.load(downloaded_path)
    
    # Cache locally if possible
    try:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        joblib.dump(model, local_path)
        logger.info(f"Cached downloaded model to '{local_path}'.")
    except Exception as cache_err:
        logger.warning(f"Could not cache model to '{local_path}': {cache_err}")

    return model
