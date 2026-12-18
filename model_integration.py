"""Integration wrapper for the existing trained `.keras` CNN model.

Preserves the exact architecture, weights, 96x96 RGB preprocessing, and
28 class labels in `fruit_vegetable_model.keras` and `labels.json`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from backend.config import KERAS_MODEL_PATH, LABELS_PATH
from backend.preprocessing import preprocess_image_bytes


def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z])([A-Z])", r"\1_\2", s1).lower()


def _apply_activation(x: np.ndarray, activation: str | None) -> np.ndarray:
    if not activation or activation == "linear":
        return x
    if activation == "relu":
        return np.maximum(x, 0.0)
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))
    if activation == "tanh":
        return np.tanh(x)
    if activation == "softmax":
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    raise ValueError(f"Unsupported activation: {activation}")


def _conv2d(
    x: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray | None,
    strides: tuple[int, int] = (1, 1),
    padding: str = "valid",
) -> np.ndarray:
    kh, kw, cin, cout = kernel.shape
    sh, sw = strides

    if padding == "same":
        _, h, w, _ = x.shape
        out_h = int(np.ceil(h / sh))
        out_w = int(np.ceil(w / sw))
        pad_h = max((out_h - 1) * sh + kh - h, 0)
        pad_w = max((out_w - 1) * sw + kw - w, 0)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        x = np.pad(x, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)))
    elif padding != "valid":
        raise ValueError(f"Unsupported padding mode: {padding}")

    patches = sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::sh, ::sw, :, :, :]
    patches = np.moveaxis(patches, 3, -1)
    n, oh, ow, _, _, _ = patches.shape
    flat_patches = patches.reshape(n * oh * ow, kh * kw * cin)
    flat_kernel = kernel.reshape(kh * kw * cin, cout)
    out = (flat_patches @ flat_kernel).reshape(n, oh, ow, cout)
    if bias is not None:
        out = out + bias
    return out


def _max_pool2d(
    x: np.ndarray,
    pool_size: tuple[int, int] = (2, 2),
    strides: tuple[int, int] = (2, 2),
    padding: str = "valid",
) -> np.ndarray:
    ph, pw = pool_size
    sh, sw = strides

    if padding == "same":
        _, h, w, _ = x.shape
        out_h = int(np.ceil(h / sh))
        out_w = int(np.ceil(w / sw))
        pad_h = max((out_h - 1) * sh + ph - h, 0)
        pad_w = max((out_w - 1) * sw + pw - w, 0)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        x = np.pad(
            x,
            ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            constant_values=-np.inf,
        )
    elif padding != "valid":
        raise ValueError(f"Unsupported pooling padding: {padding}")

    patches = sliding_window_view(x, (ph, pw), axis=(1, 2))[:, ::sh, ::sw, :, :, :]
    return patches.max(axis=(-2, -1))


def split_label(raw_label: str) -> tuple[str, str]:
    if "__" in raw_label:
        produce, condition = raw_label.split("__", 1)
        return produce, condition
    return raw_label, "Unknown"


@dataclass
class CompiledLayer:
    class_name: str
    name: str
    config: dict[str, Any]
    weights: list[np.ndarray]


class FruitVegCNNService:
    """Loads the existing `.keras` model and executes inference without altering it."""

    def __init__(
        self,
        model_path: Path = KERAS_MODEL_PATH,
        labels_path: Path = LABELS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained Keras model not found: {self.model_path}")
        if not self.labels_path.exists():
            raise FileNotFoundError(f"Labels file not found: {self.labels_path}")

        self.metadata: dict[str, Any] = {}
        self.layers: list[CompiledLayer] = []
        self.input_size: tuple[int, int] = (96, 96)
        self.num_classes: int = 28
        self.param_count: int = 0
        self.optimizer_steps: int | None = None
        self.tf_model: Any | None = None
        self.backend_name: str = "keras-archive-numpy"

        self._load_archive_metadata()
        self.labels = self._load_labels()
        self._try_load_tensorflow()

    def _load_labels(self) -> list[str]:
        data = json.loads(self.labels_path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or len(data) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} labels in {self.labels_path}, got {len(data)}."
            )
        return [str(x) for x in data]

    def _try_load_tensorflow(self) -> None:
        """Use TensorFlow/Keras natively when available; otherwise keep exact NumPy execution."""
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                import tensorflow as tf  # type: ignore

                self.tf_model = tf.keras.models.load_model(str(self.model_path), compile=False)
                self.backend_name = f"tensorflow-{tf.__version__}"
        except Exception:
            self.tf_model = None
            self.backend_name = "keras3-exact-numpy"

    def _resolve_h5_group(
        self,
        h5_layers: h5py.Group,
        layer_name: str,
        class_name: str,
        type_counts: dict[str, int],
    ) -> h5py.Group | None:
        if layer_name in h5_layers:
            return h5_layers[layer_name]
        prefix = _camel_to_snake(class_name)
        idx = type_counts.get(prefix, 0)
        type_counts[prefix] = idx + 1
        candidate = prefix if idx == 0 else f"{prefix}_{idx}"
        return h5_layers[candidate] if candidate in h5_layers else None

    def _load_archive_metadata(self) -> None:
        with zipfile.ZipFile(self.model_path, "r") as zf:
            if "metadata.json" in zf.namelist():
                self.metadata = json.loads(zf.read("metadata.json").decode("utf-8"))
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            weights_bytes = zf.read("model.weights.h5")

        if cfg.get("class_name") != "Sequential":
            raise ValueError(f"Expected Sequential model, got {cfg.get('class_name')}")

        raw_layers = cfg["config"]["layers"]
        type_counts: dict[str, int] = {}

        with h5py.File(io.BytesIO(weights_bytes), "r") as h5f:
            if "optimizer" in h5f and "vars" in h5f["optimizer"] and "0" in h5f["optimizer"]["vars"]:
                self.optimizer_steps = int(h5f["optimizer"]["vars"]["0"][()])
            h5_layers = h5f["layers"]

            for entry in raw_layers:
                cls_name = entry["class_name"]
                l_cfg = entry["config"]
                l_name = l_cfg.get("name", cls_name)

                if cls_name == "InputLayer":
                    batch_shape = l_cfg.get("batch_shape") or [None, 96, 96, 3]
                    self.input_size = (int(batch_shape[1]), int(batch_shape[2]))
                    continue

                grp = self._resolve_h5_group(h5_layers, l_name, cls_name, type_counts)
                weights: list[np.ndarray] = []
                if grp is not None and "vars" in grp:
                    for k in sorted(grp["vars"].keys(), key=lambda x: int(x)):
                        arr = np.asarray(grp["vars"][k], dtype=np.float32)
                        weights.append(arr)
                        self.param_count += int(arr.size)

                self.layers.append(
                    CompiledLayer(
                        class_name=cls_name,
                        name=l_name,
                        config=l_cfg,
                        weights=weights,
                    )
                )
                if cls_name == "Dense" and "units" in l_cfg:
                    self.num_classes = int(l_cfg["units"])

    def _forward_numpy(self, batch: np.ndarray) -> np.ndarray:
        out = batch.astype(np.float32, copy=False)
        for layer in self.layers:
            cls = layer.class_name
            cfg = layer.config

            if cls == "Rescaling":
                out = out * float(cfg.get("scale", 1.0)) + float(cfg.get("offset", 0.0))
            elif cls == "Conv2D":
                kernel = layer.weights[0]
                bias = layer.weights[1] if len(layer.weights) > 1 else None
                strides = tuple(int(v) for v in cfg.get("strides", [1, 1]))
                out = _conv2d(out, kernel, bias, strides=strides, padding=cfg.get("padding", "valid"))
                out = _apply_activation(out, cfg.get("activation"))
            elif cls == "MaxPooling2D":
                pool_size = tuple(int(v) for v in cfg.get("pool_size", [2, 2]))
                strides = tuple(int(v) for v in cfg.get("strides", pool_size))
                out = _max_pool2d(out, pool_size=pool_size, strides=strides, padding=cfg.get("padding", "valid"))
            elif cls == "GlobalAveragePooling2D":
                out = out.mean(axis=(1, 2), keepdims=bool(cfg.get("keepdims", False)))
            elif cls == "Flatten":
                out = out.reshape((out.shape[0], -1))
            elif cls == "Dense":
                kernel = layer.weights[0]
                bias = layer.weights[1] if len(layer.weights) > 1 else None
                out = out @ kernel
                if bias is not None:
                    out = out + bias
                out = _apply_activation(out, cfg.get("activation"))
            elif cls == "Dropout":
                continue
            else:
                raise ValueError(f"Unsupported layer type: {cls}")
        return out

    def predict_bytes(self, image_bytes: bytes, top_k: int = 5) -> dict[str, Any]:
        t0 = time.perf_counter()
        batch, img_info = preprocess_image_bytes(image_bytes, target_size=self.input_size)

        if self.tf_model is not None:
            probs = np.asarray(self.tf_model.predict(batch, verbose=0)[0], dtype=np.float32)
        else:
            probs = self._forward_numpy(batch)[0]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        top_k = max(1, min(top_k, len(probs)))
        top_indices = np.argsort(probs)[::-1][:top_k]

        predictions = []
        for idx in top_indices:
            i = int(idx)
            raw_label = self.labels[i]
            produce, condition = split_label(raw_label)
            predictions.append(
                {
                    "index": i,
                    "label": raw_label,
                    "produce": produce,
                    "condition": condition,
                    "probability": float(probs[i]),
                    "confidence_pct": round(float(probs[i]) * 100.0, 2),
                }
            )

        best = predictions[0]
        produce = best["produce"]
        p_healthy = 0.0
        p_unhealthy = 0.0
        for idx, raw_label in enumerate(self.labels):
            lbl_produce, lbl_cond = split_label(raw_label)
            if lbl_produce == produce:
                prob = float(probs[idx])
                if lbl_cond.lower() == "healthy":
                    p_healthy += prob
                else:
                    p_unhealthy += prob

        pair_total = p_healthy + p_unhealthy
        if pair_total > 0:
            healthy_pct = round((p_healthy / pair_total) * 100.0, 2)
            unhealthy_pct = round(100.0 - healthy_pct, 2)
        else:
            healthy_pct = 100.0 if best["condition"].lower() == "healthy" else 0.0
            unhealthy_pct = round(100.0 - healthy_pct, 2)

        return {
            "top_prediction": best,
            "health_breakdown": {
                "produce": produce,
                "status": "Healthy" if best["condition"].lower() == "healthy" else "Rotten",
                "display_status": "Healthy" if best["condition"].lower() == "healthy" else "Unhealthy (Rotten)",
                "healthy_pct": healthy_pct,
                "unhealthy_pct": unhealthy_pct,
            },
            "top_k": predictions,
            "inference_ms": round(elapsed_ms, 2),
            "image_info": img_info,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "model_file": self.model_path.name,
            "keras_version": self.metadata.get("keras_version", "unknown"),
            "date_saved": self.metadata.get("date_saved", "unknown"),
            "backend": self.backend_name,
            "input_shape": [None, self.input_size[0], self.input_size[1], 3],
            "num_classes": self.num_classes,
            "param_count": self.param_count,
            "optimizer_steps": self.optimizer_steps,
            "labels": self.labels,
        }
