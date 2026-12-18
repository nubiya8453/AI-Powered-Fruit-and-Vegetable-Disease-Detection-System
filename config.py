"""Application configuration and immutable ML asset paths."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = BASE_DIR / "uploads" / "history"
MODELS_DIR = BASE_DIR / "models"

# Existing trained CNN model and 28-class label list (read-only; never modified)
KERAS_MODEL_PATH = BASE_DIR / "fruit_vegetable_model.keras"
LABELS_PATH = BASE_DIR / "labels.json"

# Separate lightweight pretrained human/face detector
HUMAN_ONNX_MODEL_PATH = MODELS_DIR / "ultraface_rfb_320.onnx"

DATABASE_PATH = DATA_DIR / "app.db"
SECRET_KEY_FILE = DATA_DIR / ".secret_key"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB

HUMAN_FACE_CONFIDENCE_THRESHOLD = 0.72
WEBCAM_MIN_PRODUCE_CONFIDENCE = 0.14  # 14% (~4x uniform 3.57%)


def load_or_create_secret_key() -> str:
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SECRET_KEY_FILE.exists():
        stored = SECRET_KEY_FILE.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_hex(32)
    SECRET_KEY_FILE.write_text(generated, encoding="utf-8")
    return generated
