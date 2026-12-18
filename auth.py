"""Authentication blueprint: registration, login, logout, and password reset."""

from __future__ import annotations

import hashlib
import re
import secrets
import time
from functools import wraps
from typing import Any, Callable
from urllib.parse import urlparse

from flask import (
    Blueprint,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from backend.database import get_db

auth_bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def current_user() -> dict[str, Any] | None:
    user_id = session.get("user_id")
    if not user_id:
        return None
    db = get_db()
    row = db.execute(
        "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        session.clear()
        return None
    return dict(row)


def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Require an authenticated session; return 401 JSON for /api/* routes."""

    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        user = current_user()
        if user is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required. Please log in."}), 401
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def _is_safe_next_url(target: str | None) -> bool:
    if not target:
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc and target.startswith("/")


@auth_bp.route("/register", methods=["GET", "POST"])
def register() -> Any:
    if current_user() is not None:
        return redirect(url_for("dashboard.dashboard_page"))

    form_data = {"full_name": "", "email": ""}
    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""
        form_data = {"full_name": full_name, "email": email}

        errors: list[str] = []
        if len(full_name) < 2 or len(full_name) > 80:
            errors.append("Full name must be between 2 and 80 characters.")
        if not EMAIL_RE.match(email):
            errors.append("Please enter a valid email address.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters long.")
        if password != confirm_password:
            errors.append("Password and confirm password do not match.")

        db = get_db()
        if not errors:
            existing = db.execute(
                "SELECT id FROM users WHERE LOWER(email) = ?",
                (email,),
            ).fetchone()
            if existing is not None:
                errors.append("An account with this email address already exists.")

        if errors:
            for err in errors:
                flash(err, "error")
            return render_template("register.html", form=form_data), 400

        password_hash = generate_password_hash(password)
        db.execute(
            "INSERT INTO users (full_name, email, password_hash) VALUES (?, ?, ?)",
            (full_name, email, password_hash),
        )
        db.commit()
        flash("Registration successful! Please log in with your credentials.", "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html", form=form_data)


@auth_bp.route("/login", methods=["GET", "POST"])
def login() -> Any:
    if current_user() is not None:
        return redirect(url_for("dashboard.dashboard_page"))

    email_prefill = ""
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        email_prefill = email

        if not email or not password:
            flash("Please enter both email address and password.", "error")
            return render_template("login.html", email=email_prefill), 400

        db = get_db()
        user = db.execute(
            "SELECT id, full_name, email, password_hash FROM users WHERE LOWER(email) = ?",
            (email,),
        ).fetchone()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email address or password.", "error")
            return render_template("login.html", email=email_prefill), 401

        session.clear()
        session["user_id"] = int(user["id"])
        session["user_name"] = str(user["full_name"])
        session["user_email"] = str(user["email"])

        next_url = request.args.get("next") or request.form.get("next")
        if _is_safe_next_url(next_url):
            return redirect(next_url)
        return redirect(url_for("dashboard.dashboard_page"))

    return render_template("login.html", email=email_prefill)


@auth_bp.route("/logout", methods=["POST", "GET"])
def logout() -> Any:
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("auth.login"))


@auth_bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password() -> Any:
    reset_link = None
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        if not EMAIL_RE.match(email):
            flash("Please enter a valid registered email address.", "error")
            return render_template("forgot_password.html", reset_link=None), 400

        db = get_db()
        user = db.execute(
            "SELECT id, full_name FROM users WHERE LOWER(email) = ?",
            (email,),
        ).fetchone()

        if user is not None:
            raw_token = secrets.token_urlsafe(24)
            token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            expires_at = int(time.time()) + 900  # 15 minutes
            db.execute(
                "INSERT INTO password_resets (user_id, token_hash, expires_at) VALUES (?, ?, ?)",
                (int(user["id"]), token_hash, expires_at),
            )
            db.commit()
            reset_link = url_for("auth.reset_password", token=raw_token, _external=True)
            flash(
                "Password reset link generated (valid for 15 minutes). Use the link below to reset your password.",
                "success",
            )
        else:
            flash(
                "If that email is registered, a password reset link would be issued. Please verify your email or register a new account.",
                "info",
            )

    return render_template("forgot_password.html", reset_link=reset_link)


@auth_bp.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token: str) -> Any:
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    db = get_db()
    row = db.execute(
        """
        SELECT pr.id, pr.user_id, pr.expires_at, pr.used, u.email
        FROM password_resets pr
        JOIN users u ON u.id = pr.user_id
        WHERE pr.token_hash = ?
        """,
        (token_hash,),
    ).fetchone()

    if row is None or int(row["used"]) == 1 or int(row["expires_at"]) < int(time.time()):
        flash("This password reset link is invalid or has expired.", "error")
        return redirect(url_for("auth.forgot_password"))

    if request.method == "POST":
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if len(password) < 6:
            flash("New password must be at least 6 characters long.", "error")
            return render_template("reset_password.html", email=row["email"], token=token), 400
        if password != confirm_password:
            flash("Password and confirm password do not match.", "error")
            return render_template("reset_password.html", email=row["email"], token=token), 400

        new_hash = generate_password_hash(password)
        db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, int(row["user_id"])))
        db.execute("UPDATE password_resets SET used = 1 WHERE id = ?", (int(row["id"]),))
        db.commit()
        flash("Your password has been updated. Please log in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("reset_password.html", email=row["email"], token=token)
