"""Image validation and exact 96x96 RGB preprocessing matching the trained CNN."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import ALLOWED_EXTENSIONS

SUPPORTED_PIL_FORMATS = {"JPEG", "PNG"}


def validate_filename_extension(filename: str | None) -> str:
    """Validate uploaded filename extension (JPG, JPEG, PNG)."""
    if not filename or "." not in filename:
        raise ValueError("Please upload a valid image file (.jpg, .jpeg, or .png).")
    ext = filename.rsplit(".", 1)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file format. Only JPG, JPEG, and PNG images are allowed.")
    return ext


def preprocess_image_bytes(
    image_bytes: bytes,
    target_size: tuple[int, int] = (96, 96),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode and preprocess image bytes without changing original model input semantics.

    Returns a float32 tensor of shape (1, 96, 96, 3) with pixel values in 0..255
    because the trained `.keras` model includes its own `Rescaling(1/255)` layer.
    """
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt and fmt not in SUPPORTED_PIL_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{fmt}'. Please upload a JPG, JPEG, or PNG image."
                )
            img.verify()

        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            orig_w, orig_h = img.size
            if orig_w < 16 or orig_h < 16:
                raise ValueError("Image resolution is too small. Please provide a clear photo.")
            rgb = img.convert("RGB")
            resized = rgb.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32)
    except UnidentifiedImageError as exc:
        raise ValueError("Invalid or corrupted image file. Please upload a valid JPG or PNG.") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unable to read image file: {exc}") from exc

    return np.expand_dims(arr, axis=0), {
        "original_width": int(orig_w),
        "original_height": int(orig_h),
        "model_input": [int(target_size[0]), int(target_size[1]), 3],
        "format": fmt or "PNG",
    }
