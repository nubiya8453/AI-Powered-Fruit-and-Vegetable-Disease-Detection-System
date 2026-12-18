"""Flask application factory and entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from backend.auth import auth_bp, current_user
from backend.config import (
    BASE_DIR,
    KERAS_MODEL_PATH,
    LABELS_PATH,
    MAX_UPLOAD_BYTES,
    load_or_create_secret_key,
)
from backend.dashboard import dashboard_bp
from backend.database import close_db, init_db
from backend.human_detection import HumanDetector
from backend.model_integration import FruitVegCNNService


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["SECRET_KEY"] = load_or_create_secret_key()
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    if test_config:
        app.config.update(test_config)

    db_path = Path(app.config["DATABASE_PATH"]) if "DATABASE_PATH" in app.config else None
    init_db(db_path)

    app.extensions["cnn_service"] = FruitVegCNNService(KERAS_MODEL_PATH, LABELS_PATH)
    app.extensions["human_detector"] = HumanDetector()

    @app.teardown_appcontext
    def _teardown(exc: BaseException | None) -> None:
        close_db(exc)

    @app.context_processor
    def _inject_globals() -> dict[str, Any]:
        return {
            "project_title": "AI-Powered Fruit and Vegetable Disease Detection System",
            "active_user": current_user(),
        }

    @app.errorhandler(413)
    def _too_large(_err: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"error": "File is too large. Maximum allowed size is 16 MB."}), 413
        return render_template("error.html", code=413, message="Uploaded file exceeds 16 MB limit."), 413

    @app.errorhandler(404)
    def _not_found(_err: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return render_template("error.html", code=404, message="Page not found."), 404

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Powered Fruit & Vegetable Disease Detection Web App")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8090, help="Port to listen on (default: 8090)")
    args = parser.parse_args()

    app = create_app()
    cnn = app.extensions["cnn_service"]
    detector = app.extensions["human_detector"]
    print(
        f"Loaded {cnn.model_path.name} ({cnn.param_count:,} params, {cnn.num_classes} classes, "
        f"backend={cnn.backend_name}, human_detector={'ready' if detector.available else 'client-only'})"
    )
    print(f"Web application running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
