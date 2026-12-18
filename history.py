"""Prediction history persistence and retrieval."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from flask import current_app, has_app_context

from backend.config import UPLOADS_DIR
from backend.database import get_db


def _uploads_dir() -> Path:
    if has_app_context() and current_app.config.get("UPLOADS_DIR"):
        return Path(current_app.config["UPLOADS_DIR"])
    return UPLOADS_DIR


def save_prediction_record(
    user_id: int,
    user_name: str,
    image_bytes: bytes,
    ext: str,
    source: str,
    prediction: dict[str, Any],
) -> dict[str, Any]:
    """Persist prediction image to disk and insert metadata into SQLite."""
    safe_ext = ext.lower().lstrip(".")
    if safe_ext not in {"jpg", "jpeg", "png"}:
        safe_ext = "png"

    user_dir = _uploads_dir() / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.{safe_ext}"
    rel_path = f"user_{user_id}/{filename}"
    (user_dir / filename).write_bytes(image_bytes)

    top = prediction["top_prediction"]
    hb = prediction["health_breakdown"]
    condition = "Healthy" if top["condition"].lower() == "healthy" else "Rotten"

    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO prediction_history (
            user_id, user_name, image_filename, source,
            predicted_label, produce_name, condition,
            confidence, healthy_pct, unhealthy_pct
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            user_name,
            rel_path,
            source,
            top["label"],
            top["produce"],
            condition,
            float(top["confidence_pct"]),
            float(hb["healthy_pct"]),
            float(hb["unhealthy_pct"]),
        ),
    )
    db.commit()
    record_id = int(cursor.lastrowid)
    return get_history_item(user_id, record_id) or {}


def list_user_history(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    db = get_db()
    rows = db.execute(
        """
        SELECT id, user_id, user_name, image_filename, source,
               predicted_label, produce_name, condition,
               confidence, healthy_pct, unhealthy_pct, created_at
        FROM prediction_history
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def get_history_item(user_id: int, item_id: int) -> dict[str, Any] | None:
    db = get_db()
    row = db.execute(
        """
        SELECT id, user_id, user_name, image_filename, source,
               predicted_label, produce_name, condition,
               confidence, healthy_pct, unhealthy_pct, created_at
        FROM prediction_history
        WHERE id = ? AND user_id = ?
        """,
        (item_id, user_id),
    ).fetchone()
    return dict(row) if row is not None else None


def resolve_history_image_path(user_id: int, rel_filename: str) -> Path | None:
    expected_prefix = f"user_{user_id}/"
    if not rel_filename.startswith(expected_prefix):
        return None
    root = _uploads_dir().resolve()
    candidate = (root / rel_filename).resolve()
    if root not in candidate.parents or not candidate.is_file():
        return None
    return candidate


def delete_history_item(user_id: int, item_id: int) -> bool:
    item = get_history_item(user_id, item_id)
    if item is None:
        return False
    img_path = resolve_history_image_path(user_id, item["image_filename"])
    if img_path is not None and img_path.exists():
        img_path.unlink()
    db = get_db()
    db.execute("DELETE FROM prediction_history WHERE id = ? AND user_id = ?", (item_id, user_id))
    db.commit()
    return True
