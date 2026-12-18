# AI-Powered Fruit and Vegetable Disease Detection System

Complete Flask web application integrating the existing trained 28-class `.keras` CNN model (`fruit_vegetable_model.keras`) with user authentication, SQLite persistence, prediction history, and independent webcam human detection.

## Project Structure
- `app.py` — Flask app factory & CLI entry point
- `server.py` — Compatibility launcher calling `app.main()`
- `fruit_vegetable_model.keras` — Existing trained 28-class CNN model (untouched)
- `labels.json` — Existing 28 class labels (`Apple__Healthy` … `Tomato__Rotten`)
- `models/ultraface_rfb_320.onnx` — Separate lightweight pretrained human/face detector
- `backend/`
  - `config.py` — Paths, thresholds, and secret key management
  - `database.py` — SQLite schema & connection helpers
  - `auth.py` — Registration, login, logout, password hashing, forgot/reset password
  - `preprocessing.py` — JPG/JPEG/PNG validation and exact `96×96` RGB preprocessing
  - `model_integration.py` — Preserved `.keras` CNN loader & inference
  - `human_detection.py` — Separate ONNX human/face detector
  - `webcam.py` — Webcam pipeline blocking human frames before CNN inference
  - `history.py` — Per-user prediction history storage
  - `dashboard.py` — Landing, dashboard, history, and API routes
- `templates/` — Jinja2 HTML templates (`landing.html`, `login.html`, `register.html`, `forgot_password.html`, `reset_password.html`, `dashboard.html`, `history.html`)
- `static/` — CSS (`css/style.css`) and JavaScript (`js/dashboard.js`, `js/webcam.js`, `js/history.js`)

## Run Locally
```bash
python app.py --port 8090
```
Then open `http://127.0.0.1:8090/`.
