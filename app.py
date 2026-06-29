"""
app.py
------
Main Flask application for the AI Health Symptom Checker.
Handles routing, authentication, prediction, and report generation.
"""

import os
import json
import sqlite3
import threading
from datetime import datetime
from functools import wraps
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify, send_file, abort,
)
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(__file__)
CACHE_DIR = os.path.join(BASE_DIR, ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(CACHE_DIR, "matplotlib"))
os.environ.setdefault("HF_HOME", os.path.join(CACHE_DIR, "huggingface"))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(CACHE_DIR, "huggingface", "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(CACHE_DIR, "huggingface", "transformers"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Project modules
from symptom_checker  import predict
from ai_suggestions   import get_suggestions, get_chatbot_response
from visualizations   import plot_prediction_confidence, generate_all_charts
from report_generator import generate_report

# ── App configuration ─────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "aihsc-dev-secret-key-2024")

DATABASE     = os.path.join(BASE_DIR, "database", "health.db")
REPORTS_DIR  = os.path.join(BASE_DIR, "reports")
MODEL_PATH   = os.path.join(BASE_DIR, "models", "disease_model.pkl")

os.makedirs(os.path.dirname(DATABASE), exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "static", "charts"), exist_ok=True)

# ── Database helpers ──────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they do not exist."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT    UNIQUE NOT NULL,
            email    TEXT    UNIQUE NOT NULL,
            password TEXT    NOT NULL,
            created  TEXT    DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            symptoms   TEXT    NOT NULL,
            disease    TEXT    NOT NULL,
            confidence REAL    NOT NULL,
            created    TEXT    DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
    """)
    conn.commit()
    conn.close()


# ── Auth decorator ─────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ── Background tasks ──────────────────────────────────────────────────────────
def _background_init():
    """Train model if missing; generate charts. Runs in a background thread."""
    if not os.path.exists(MODEL_PATH):
        print("[app] Model not found - training now (this may take a moment)...")
        try:
            from model_training import train
            train()
        except Exception as e:
            print(f"[app] Model training failed: {e}")
    generate_all_charts()


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ---------- Auth ----------

@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email",    "").strip()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm",  "")

        if not all([username, email, password, confirm]):
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if password != confirm:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("register.html")

        hashed = generate_password_hash(password)
        try:
            conn = get_db()
            conn.execute(
                "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                (username, email, hashed)
            )
            conn.commit()
            conn.close()
            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username or email already exists.", "danger")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["user_id"]  = user["id"]
            session["username"] = user["username"]
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# ---------- Dashboard ----------

@app.route("/dashboard")
@login_required
def dashboard():
    # Fetch recent predictions for this user
    conn = get_db()
    history = conn.execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY created DESC LIMIT 5",
        (session["user_id"],)
    ).fetchall()
    conn.close()
    return render_template("dashboard.html", history=history)


# ---------- Prediction ----------

@app.route("/predict", methods=["POST"])
@login_required
def predict_disease():
    symptoms_input = request.form.get("symptoms", "").strip()

    if not symptoms_input:
        flash("Please enter at least one symptom.", "warning")
        return redirect(url_for("dashboard"))

    # ML prediction
    result = predict(symptoms_input)

    if result.get("error"):
        flash(f"Prediction error: {result['error']}", "danger")
        return redirect(url_for("dashboard"))

    disease    = result["disease"]
    confidence = result["confidence"]
    matched    = result.get("matched_symptoms", [])
    top_preds  = result.get("top_predictions", [])

    # AI suggestions
    ai_result   = get_suggestions(disease, matched)
    suggestions = ai_result["suggestions"]

    # Generate confidence chart
    try:
        if top_preds:
            plot_prediction_confidence(top_preds)
    except Exception:
        pass

    # Save to DB
    conn = get_db()
    conn.execute(
        "INSERT INTO predictions (user_id, symptoms, disease, confidence) VALUES (?, ?, ?, ?)",
        (session["user_id"], symptoms_input, disease, confidence)
    )
    conn.commit()
    conn.close()

    # Store in session for report generation
    session["last_prediction"] = {
        "symptoms_input": symptoms_input,
        "prediction"    : result,
        "suggestions"   : suggestions,
    }

    return render_template(
        "dashboard.html",
        prediction   = result,
        suggestions  = suggestions,
        ai_source    = ai_result["source"],
        show_results = True,
        history      = [],
    )


# ---------- Report ----------

@app.route("/report")
@login_required
def report():
    last = session.get("last_prediction")
    if not last:
        flash("No prediction found. Please check symptoms first.", "warning")
        return redirect(url_for("dashboard"))
    return render_template("report.html", data=last)


@app.route("/report/download")
@login_required
def download_report():
    last = session.get("last_prediction")
    if not last:
        abort(404)

    username   = session.get("username", "User")
    filename   = f"report_{session['user_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

    try:
        path = generate_report(
            username        = username,
            symptoms_input  = last["symptoms_input"],
            prediction      = last["prediction"],
            suggestions     = last["suggestions"],
            report_filename = filename,
        )
        return send_file(path, as_attachment=True, download_name=filename)
    except Exception as e:
        flash(f"Could not generate PDF: {e}", "danger")
        return redirect(url_for("report"))


# ---------- Chatbot ----------

@app.route("/chatbot")
@login_required
def chatbot():
    return render_template("chatbot.html")


@app.route("/chatbot/message", methods=["POST"])
@login_required
def chatbot_message():
    data    = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"response": "Please type a message."})
    response = get_chatbot_response(message)
    return jsonify({"response": response})


# ---------- API: chart check ----------

@app.route("/api/charts-ready")
def charts_ready():
    charts = ["disease_frequency.png", "symptom_frequency.png", "symptom_heatmap.png"]
    chart_dir = os.path.join(BASE_DIR, "static", "charts")
    ready = all(os.path.exists(os.path.join(chart_dir, c)) for c in charts)
    return jsonify({"ready": ready})


# ── Bootstrap ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    # Train model and generate charts in background (non-blocking startup)
    t = threading.Thread(target=_background_init, daemon=True)
    t.start()
    print("\n" + "="*55)
    print("  AI Health Symptom Checker")
    print("  Running at: http://127.0.0.1:5000")
    print("="*55 + "\n")
    app.run(debug=True, use_reloader=False, port=5000)
