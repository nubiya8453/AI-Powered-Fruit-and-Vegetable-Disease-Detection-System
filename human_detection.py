"""Independent human/person detection module.

Runs separately from the fruit & vegetable CNN model (`fruit_vegetable_model.keras`)
so human frames are intercepted before the produce classifier is ever invoked.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from backend.config import HUMAN_FACE_CONFIDENCE_THRESHOLD, HUMAN_ONNX_MODEL_PATH


class HumanDetector:
    """Lightweight pretrained UltraFace ONNX detector via ONNX Runtime."""

    def __init__(
        self,
        model_path: Path = HUMAN_ONNX_MODEL_PATH,
        threshold: float = HUMAN_FACE_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.session: ort.InferenceSession | None = None
        self.input_name: str = "input"

        if self.model_path.exists():
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self.session = ort.InferenceSession(
                str(self.model_path),
                opts,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name

    @property
    def available(self) -> bool:
        return self.session is not None

    def detect_human(self, image_bytes: bytes) -> dict[str, Any]:
        """Return whether a human face/person is detected in `image_bytes`."""
        if self.session is None:
            return {
                "human_detected": False,
                "confidence": 0.0,
                "detector": "unavailable",
            }

        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            resized = img.resize((320, 240), Image.Resampling.BILINEAR)
            arr = (np.asarray(resized, dtype=np.float32) - 127.0) / 128.0

        nchw = np.transpose(arr, (2, 0, 1))[None, ...]
        scores, _boxes = self.session.run(None, {self.input_name: nchw})
        face_scores = scores[0, :, 1]
        max_conf = float(np.max(face_scores)) if face_scores.size else 0.0
        above_thresh = int(np.sum(face_scores >= self.threshold))

        return {
            "human_detected": max_conf >= self.threshold,
            "confidence": round(max_conf, 4),
            "detections": above_thresh,
            "detector": "ultraface_rfb_320_onnx",
        }
