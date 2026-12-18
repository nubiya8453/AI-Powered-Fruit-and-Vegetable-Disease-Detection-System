"""End-to-end integration tests for the Fruit & Vegetable Disease Detection web app."""

from __future__ import annotations

import base64
import hashlib
import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from backend.config import KERAS_MODEL_PATH, LABELS_PATH


def _cropped_rotten_apple_bytes() -> bytes:
    sample_screenshot = Path(
        r"C:/Users/ADMIN/.gemini/antigravity/brain/5878e26a-4035-4022-a733-2fafde173c6e/.user_uploaded/media_1797064664065_f128abb1.jpg"
    )
    if sample_screenshot.exists():
        with Image.open(sample_screenshot) as img:
            crop = img.crop((105, 58, 390, 310)).convert("RGB")
            buf = io.BytesIO()
            crop.save(buf, format="JPEG")
            return buf.getvalue()
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (180, 45, 35)).save(buf, format="JPEG")
    return buf.getvalue()


class FruitVegAppTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.uploads_dir = Path(self.tmpdir.name) / "uploads"
        self.app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": str(self.db_path),
                "UPLOADS_DIR": str(self.uploads_dir),
            }
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _register_and_login(self, name: str = "Ramesh Kumar", email: str = "ramesh@example.com", password: str = "secret123") -> None:
        res = self.client.post(
            "/register",
            data={
                "full_name": name,
                "email": email,
                "password": password,
                "confirm_password": password,
            },
            follow_redirects=False,
        )
        self.assertEqual(res.status_code, 302)
        res = self.client.post(
            "/login",
            data={"email": email, "password": password},
            follow_redirects=False,
        )
        self.assertEqual(res.status_code, 302)
        self.assertIn("/dashboard", res.headers["Location"])

    def test_01_model_unchanged_and_loaded(self) -> None:
        self.assertEqual(self.client.get("/favicon.ico").status_code, 204)
        digest = hashlib.sha256(KERAS_MODEL_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, "bb52044b95960b8e9d17361f93845f7e57cf5c18076678b32588e6e03fc7bb2e")
        cnn = self.app.extensions["cnn_service"]
        self.assertEqual(cnn.num_classes, 28)
        self.assertEqual(cnn.input_size, (96, 96))
        self.assertEqual(cnn.param_count, 29564)
        self.assertEqual(cnn.optimizer_steps, 13770)
        self.assertEqual(len(cnn.labels), 28)
        self.assertTrue(LABELS_PATH.exists())

    def test_02_auth_protection_and_registration_validation(self) -> None:
        # Dashboard & API blocked when logged out
        self.assertEqual(self.client.get("/dashboard").status_code, 302)
        self.assertEqual(self.client.get("/history").status_code, 302)
        self.assertEqual(self.client.get("/api/history").status_code, 401)
        self.assertEqual(self.client.post("/api/predict").status_code, 401)

        # Password mismatch rejected
        bad = self.client.post(
            "/register",
            data={
                "full_name": "Test User",
                "email": "test@example.com",
                "password": "password1",
                "confirm_password": "password2",
            },
        )
        self.assertEqual(bad.status_code, 400)
        self.assertIn(b"do not match", bad.data)

        # Valid registration hashes password in SQLite
        self._register_and_login()
        conn = sqlite3.connect(str(self.db_path))
        row = conn.execute("SELECT password_hash FROM users WHERE email = 'ramesh@example.com'").fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertNotEqual(row[0], "secret123")
        self.assertIn(":", row[0])

        # Duplicate email blocked
        self.client.get("/logout")
        dup = self.client.post(
            "/register",
            data={
                "full_name": "Another User",
                "email": "RAMESH@example.com",
                "password": "password1",
                "confirm_password": "password1",
            },
        )
        self.assertEqual(dup.status_code, 400)
        self.assertIn(b"already exists", dup.data)

    def test_03_login_dashboard_logout_and_forgot_password(self) -> None:
        self._register_and_login()
        dash = self.client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.assertIn(b"Welcome, Ramesh Kumar", dash.data)
        self.assertIn(b"AI-Powered Fruit and Vegetable Disease Detection System", dash.data)

        # Logout blocks dashboard again
        self.client.post("/logout")
        self.assertEqual(self.client.get("/dashboard").status_code, 302)

        # Forgot password -> reset -> login with new password
        fp = self.client.post("/forgot-password", data={"email": "ramesh@example.com"})
        self.assertEqual(fp.status_code, 200)
        html = fp.data.decode("utf-8")
        marker = "/reset-password/"
        self.assertIn(marker, html)
        token = html.split(marker, 1)[1].split('"', 1)[0]

        rp = self.client.post(
            f"/reset-password/{token}",
            data={"password": "newpass99", "confirm_password": "newpass99"},
            follow_redirects=False,
        )
        self.assertEqual(rp.status_code, 302)
        login_res = self.client.post(
            "/login",
            data={"email": "ramesh@example.com", "password": "newpass99"},
            follow_redirects=False,
        )
        self.assertEqual(login_res.status_code, 302)

    def test_04_upload_prediction_and_history_isolation(self) -> None:
        self._register_and_login()

        # Invalid extension rejected
        bad_ext = self.client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b"not an image"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 400)

        # Corrupted JPG rejected
        bad_img = self.client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b"corrupted"), "apple.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_img.status_code, 400)

        # Valid rotten apple JPG classified & persisted
        apple_bytes = _cropped_rotten_apple_bytes()
        pred_res = self.client.post(
            "/api/predict",
            data={"file": (io.BytesIO(apple_bytes), "rotten_apple.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(pred_res.status_code, 200)
        payload = pred_res.get_json()
        self.assertFalse(payload["human_detected"])
        self.assertEqual(payload["top_prediction"]["produce"], "Apple")
        self.assertEqual(payload["top_prediction"]["condition"], "Rotten")
        self.assertIsNotNone(payload["history_item"])

        hist_res = self.client.get("/api/history")
        self.assertEqual(hist_res.status_code, 200)
        items = hist_res.get_json()["items"]
        self.assertEqual(len(items), 1)
        item_id = items[0]["id"]
        img_url = items[0]["image_url"]
        with self.client.get(img_url) as img_res:
            self.assertEqual(img_res.status_code, 200)

        # Second user cannot access or delete first user's history
        self.client.post("/logout")
        self._register_and_login(name="Second User", email="second@example.com", password="password2")
        self.assertEqual(len(self.client.get("/api/history").get_json()["items"]), 0)
        self.assertEqual(self.client.get(img_url).status_code, 403)
        self.assertEqual(self.client.delete(f"/api/history/{item_id}").status_code, 404)

    def test_05_human_detection_blocks_cnn_inference(self) -> None:
        self._register_and_login()
        detector = self.app.extensions["human_detector"]
        self.assertTrue(detector.available)

        img_bytes = _cropped_rotten_apple_bytes()
        b64 = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")
        cnn = self.app.extensions["cnn_service"]

        # 1) Client MediaPipe flag must block CNN completely
        with patch.object(cnn, "predict_bytes", side_effect=AssertionError("CNN must not be called for humans")):
            res1 = self.client.post(
                "/api/webcam-frame",
                json={"image": b64, "client_human_detected": True, "save_history": True},
            )
            self.assertEqual(res1.status_code, 200)
            d1 = res1.get_json()
            self.assertTrue(d1["human_detected"])
            self.assertEqual(d1["message"], "Human Detected! Please Show a Fruit or Vegetable.")
            self.assertNotIn("top_prediction", d1)

        # 2) Server ONNX human detection must also block CNN completely
        with (
            patch.object(
                detector,
                "detect_human",
                return_value={"human_detected": True, "confidence": 0.96, "detections": 1, "detector": "ultraface_rfb_320_onnx"},
            ),
            patch.object(cnn, "predict_bytes", side_effect=AssertionError("CNN must not be called for humans")),
        ):
            res2 = self.client.post(
                "/api/webcam-frame",
                json={"image": b64, "client_human_detected": False, "save_history": True},
            )
            self.assertEqual(res2.status_code, 200)
            d2 = res2.get_json()
            self.assertTrue(d2["human_detected"])
            self.assertEqual(d2["message"], "Human Detected! Please Show a Fruit or Vegetable.")

            res3 = self.client.post(
                "/api/predict",
                data={"file": (io.BytesIO(img_bytes), "selfie.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(res3.status_code, 200)
            d3 = res3.get_json()
            self.assertTrue(d3["human_detected"])
            self.assertEqual(d3["message"], "Human Detected! Please Show a Fruit or Vegetable.")

        # Human frames must not be saved to prediction history
        self.assertEqual(len(self.client.get("/api/history").get_json()["items"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
