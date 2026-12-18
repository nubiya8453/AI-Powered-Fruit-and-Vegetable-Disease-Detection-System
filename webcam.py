"""Live webcam frame evaluation pipeline.

Order of operations for every webcam frame:
1. Validate/decode frame.
2. Run independent human detection (`HumanDetector`).
3. If a human is detected -> STOP immediately and return the prompt message
   without invoking the fruit/vegetable CNN.
4. Otherwise -> run the untouched `.keras` CNN and return produce classification
   (or a clear prompt if no fruit/vegetable is confidently visible).
"""

from __future__ import annotations

from typing import Any

from backend.config import WEBCAM_MIN_PRODUCE_CONFIDENCE
from backend.human_detection import HumanDetector
from backend.model_integration import FruitVegCNNService

HUMAN_DETECTED_MESSAGE = "Human Detected! Please Show a Fruit or Vegetable."
NO_PRODUCE_MESSAGE = (
    "Camera could not clearly detect a fruit or vegetable. "
    "Please center a fruit or vegetable in good lighting."
)


def evaluate_webcam_frame(
    image_bytes: bytes,
    human_detector: HumanDetector,
    cnn_service: FruitVegCNNService,
    client_human_detected: bool = False,
) -> dict[str, Any]:
    """Evaluate a single webcam frame safely without sending human images to CNN."""
    if client_human_detected:
        return {
            "status": "human_detected",
            "human_detected": True,
            "message": HUMAN_DETECTED_MESSAGE,
            "detector": "client_mediapipe",
        }

    human_result = human_detector.detect_human(image_bytes)
    if human_result["human_detected"]:
        return {
            "status": "human_detected",
            "human_detected": True,
            "human_confidence": human_result["confidence"],
            "message": HUMAN_DETECTED_MESSAGE,
            "detector": human_result["detector"],
        }

    prediction = cnn_service.predict_bytes(image_bytes, top_k=5)
    top_prob = float(prediction["top_prediction"]["probability"])
    if top_prob < WEBCAM_MIN_PRODUCE_CONFIDENCE:
        return {
            "status": "no_produce",
            "human_detected": False,
            "message": NO_PRODUCE_MESSAGE,
            "inference_ms": prediction["inference_ms"],
        }

    return {
        "status": "ok",
        "human_detected": False,
        "prediction": prediction,
    }
