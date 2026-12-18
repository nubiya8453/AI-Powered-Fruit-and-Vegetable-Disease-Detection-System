"""Dashboard, prediction, webcam, and history routes."""

from __future__ import annotations

import base64
from typing import Any

from flask import (
    Blueprint,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
    url_for,
)

from backend.auth import current_user, login_required
from backend.history import (
    delete_history_item,
    list_user_history,
    resolve_history_image_path,
    save_prediction_record,
)
from backend.model_integration import split_label
from backend.preprocessing import preprocess_image_bytes, validate_filename_extension
from backend.webcam import HUMAN_DETECTED_MESSAGE, evaluate_webcam_frame

dashboard_bp = Blueprint("dashboard", __name__)


def _decode_data_url(data_url: str) -> tuple[bytes, str]:
    if not data_url:
        raise ValueError("No image payload provided.")
    ext = "png"
    b64_part = data_url
    if data_url.startswith("data:") and "," in data_url:
        header, b64_part = data_url.split(",", 1)
        if "image/jpeg" in header or "image/jpg" in header:
            ext = "jpg"
        elif "image/png" in header:
            ext = "png"
        elif "image/" in header:
            mime_sub = header.split("image/", 1)[1].split(";", 1)[0].strip().lower()
            ext = mime_sub
    try:
        raw = base64.b64decode(b64_part, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    return raw, ext


def _serialize_history_item(item: dict[str, Any]) -> dict[str, Any]:
    rel = item["image_filename"]
    user_id_part, fname = rel.split("/", 1)
    uid = int(user_id_part.replace("user_", ""))
    return {
        **item,
        "image_url": url_for("dashboard.serve_history_image", user_id=uid, filename=fname),
    }


@dashboard_bp.route("/")
def landing() -> Any:
    user = current_user()
    cnn = current_app.extensions["cnn_service"]
    produces = sorted({split_label(lbl)[0] for lbl in cnn.labels})
    return render_template("landing.html", user=user, produces=produces, summary=cnn.summary())


@dashboard_bp.route("/dashboard")
@login_required
def dashboard_page() -> Any:
    user = current_user()
    assert user is not None
    cnn = current_app.extensions["cnn_service"]
    detector = current_app.extensions["human_detector"]
    recent_raw = list_user_history(int(user["id"]), limit=6)
    recent = [_serialize_history_item(item) for item in recent_raw]
    produces = sorted({split_label(lbl)[0] for lbl in cnn.labels})
    return render_template(
        "dashboard.html",
        user=user,
        summary=cnn.summary(),
        human_detector_ready=detector.available,
        recent_history=recent,
        produces=produces,
    )


@dashboard_bp.route("/history")
@login_required
def history_page() -> Any:
    user = current_user()
    assert user is not None
    items = [_serialize_history_item(item) for item in list_user_history(int(user["id"]), limit=100)]
    return render_template("history.html", user=user, history_items=items)


@dashboard_bp.route("/uploads/history/<int:user_id>/<path:filename>")
@login_required
def serve_history_image(user_id: int, filename: str) -> Any:
    user = current_user()
    assert user is not None
    if int(user["id"]) != user_id:
        return jsonify({"error": "Forbidden"}), 403
    safe_name = filename.replace("\\", "/").split("/")[-1]
    img_path = resolve_history_image_path(user_id, f"user_{user_id}/{safe_name}")
    if img_path is None:
        return jsonify({"error": "Image not found"}), 404
    return send_file(img_path)


@dashboard_bp.route("/favicon.ico")
def favicon() -> Any:
    return "", 204


@dashboard_bp.route("/api/health", methods=["GET"])
def api_health() -> Any:
    cnn = current_app.extensions["cnn_service"]
    detector = current_app.extensions["human_detector"]
    return jsonify(
        {
            "status": "ok",
            **cnn.summary(),
            "human_detector": "ultraface_rfb_320_onnx" if detector.available else "client_mediapipe_only",
        }
    )


@dashboard_bp.route("/api/predict", methods=["POST"])
@login_required
def api_predict() -> Any:
    user = current_user()
    assert user is not None
    cnn = current_app.extensions["cnn_service"]
    detector = current_app.extensions["human_detector"]

    source = "upload"
    save_history = True

    try:
        if "file" in request.files:
            uploaded = request.files["file"]
            ext = validate_filename_extension(uploaded.filename)
            image_bytes = uploaded.read()
            source = request.form.get("source", "upload")
            save_history = request.form.get("save_history", "true").lower() != "false"
        elif request.is_json:
            payload = request.get_json(silent=True) or {}
            image_bytes, ext = _decode_data_url(str(payload.get("image", "")))
            if ext not in {"jpg", "jpeg", "png"}:
                raise ValueError("Unsupported image format. Only JPG, JPEG, and PNG are allowed.")
            source = str(payload.get("source", "upload"))
            save_history = bool(payload.get("save_history", True))
        else:
            return jsonify({"error": "Please upload a JPG, JPEG, or PNG image file."}), 400

        # Validate image bytes before any inference
        preprocess_image_bytes(image_bytes, target_size=cnn.input_size)

        # Independent human detection runs BEFORE the fruit/vegetable CNN
        human_res = detector.detect_human(image_bytes)
        if human_res["human_detected"]:
            return jsonify(
                {
                    "status": "human_detected",
                    "human_detected": True,
                    "human_confidence": human_res["confidence"],
                    "message": HUMAN_DETECTED_MESSAGE,
                }
            )

        prediction = cnn.predict_bytes(image_bytes, top_k=5)
        history_item = None
        if save_history:
            saved = save_prediction_record(
                user_id=int(user["id"]),
                user_name=str(user["full_name"]),
                image_bytes=image_bytes,
                ext=ext,
                source=source,
                prediction=prediction,
            )
            history_item = _serialize_history_item(saved) if saved else None

        return jsonify(
            {
                "status": "ok",
                "human_detected": False,
                **prediction,
                "history_item": history_item,
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@dashboard_bp.route("/api/webcam-frame", methods=["POST"])
@login_required
def api_webcam_frame() -> Any:
    user = current_user()
    assert user is not None
    cnn = current_app.extensions["cnn_service"]
    detector = current_app.extensions["human_detector"]

    payload = request.get_json(silent=True) or {}
    client_human = bool(payload.get("client_human_detected", False))
    save_history = bool(payload.get("save_history", False))

    if client_human:
        return jsonify(
            {
                "status": "human_detected",
                "human_detected": True,
                "message": HUMAN_DETECTED_MESSAGE,
                "detector": "client_mediapipe",
            }
        )

    try:
        image_bytes, ext = _decode_data_url(str(payload.get("image", "")))
        preprocess_image_bytes(image_bytes, target_size=cnn.input_size)
        result = evaluate_webcam_frame(
            image_bytes=image_bytes,
            human_detector=detector,
            cnn_service=cnn,
            client_human_detected=False,
        )

        if result.get("status") == "ok" and save_history:
            saved = save_prediction_record(
                user_id=int(user["id"]),
                user_name=str(user["full_name"]),
                image_bytes=image_bytes,
                ext=ext,
                source="webcam",
                prediction=result["prediction"],
            )
            result["history_item"] = _serialize_history_item(saved) if saved else None

        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Webcam analysis failed: {exc}"}), 500


@dashboard_bp.route("/api/history", methods=["GET"])
@login_required
def api_list_history() -> Any:
    user = current_user()
    assert user is not None
    items = [_serialize_history_item(item) for item in list_user_history(int(user["id"]), limit=100)]
    return jsonify({"items": items})


@dashboard_bp.route("/api/history/<int:item_id>", methods=["DELETE"])
@login_required
def api_delete_history(item_id: int) -> Any:
    user = current_user()
    assert user is not None
    deleted = delete_history_item(int(user["id"]), item_id)
    if not deleted:
        return jsonify({"error": "History entry not found"}), 404
    return jsonify({"deleted": True, "id": item_id})
