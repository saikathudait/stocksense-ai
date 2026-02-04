import json
import logging
import os
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "app.db"

FEATURE_NAMES = [
    "return_1d",
    "return_3d",
    "return_5d",
    "ma_5",
    "ma_10",
    "momentum_5",
    "volatility_5",
    "volume_change",
    "hl_range",
    "vwap",
]

FEATURE_META = {
    "return_1d": {
        "label": "Price change (last 1 day)",
        "placeholder": "0.01",
        "sample": "0.01",
        "help": "How much the price moved since yesterday. Use decimals: 0.01 = up 1%, -0.01 = down 1%.",
    },
    "return_3d": {
        "label": "Price change (last 3 days)",
        "placeholder": "0.03",
        "sample": "0.03",
        "help": "Price change over the last 3 days (decimal). Example: 0.02 = up 2%.",
    },
    "return_5d": {
        "label": "Price change (last 5 days)",
        "placeholder": "0.05",
        "sample": "0.05",
        "help": "Price change over the last 5 days (decimal).",
    },
    "ma_5": {
        "label": "Average price (last 5 days)",
        "placeholder": "102.5",
        "sample": "102.5",
        "help": "Average closing price over the last 5 days (same units as the stock price).",
    },
    "ma_10": {
        "label": "Average price (last 10 days)",
        "placeholder": "101.8",
        "sample": "101.8",
        "help": "Average closing price over the last 10 days.",
    },
    "momentum_5": {
        "label": "Price difference vs 5 days ago",
        "placeholder": "1.2",
        "sample": "1.2",
        "help": "Today’s close minus the close 5 days ago (in dollars). Negative means price fell.",
    },
    "volatility_5": {
        "label": "Price volatility (last 5 days)",
        "placeholder": "0.02",
        "sample": "0.02",
        "help": "How much the price swings recently. Small decimal like 0.02.",
    },
    "volume_change": {
        "label": "Volume change (last day)",
        "placeholder": "0.05",
        "sample": "0.05",
        "help": "How much trading volume changed since yesterday. 0.10 = 10% more.",
    },
    "hl_range": {
        "label": "Daily price range",
        "placeholder": "0.015",
        "sample": "0.015",
        "help": "How wide today’s price moved. (High - Low) / Close (small decimal).",
    },
    "vwap": {
        "label": "Average traded price (VWAP)",
        "placeholder": "102.1",
        "sample": "102.1",
        "help": "Average price weighted by volume for the day.",
    },
}

MODEL_FILES = {
    "random_forest": "random_forest.pkl",
    "xgboost": "xgboost.pkl",
    "lightgbm": "lightgbm.pkl",
}

DEFAULT_MODEL_KEY = "xgboost"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change")


def load_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return joblib.load(path)


def load_models():
    errors = {}
    models = {}
    for key, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        try:
            models[key] = load_pickle(path)
        except Exception as exc:
            errors[key] = str(exc)
            logger.exception("Failed to load model %s", path)
    try:
        scaler = load_pickle(MODELS_DIR / "scaler.pkl")
    except Exception as exc:
        scaler = None
        errors["scaler"] = str(exc)
        logger.exception("Failed to load scaler")
    return models, scaler, errors


MODELS, SCALER, LOAD_ERRORS = load_models()


def init_db():
    DATA_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                movement TEXT,
                probability REAL,
                input_json TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        conn.commit()


init_db()


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_user_by_username(username: str):
    with get_db() as conn:
        return conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()


def create_user(username: str, password: str):
    password_hash = generate_password_hash(password)
    created_at = datetime.utcnow().isoformat()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, password_hash, created_at),
        )
        conn.commit()


def log_prediction(user_id: int, mode: str, movement, probability, payload: dict):
    created_at = datetime.utcnow().isoformat()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO predictions (user_id, created_at, mode, movement, probability, input_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, created_at, mode, movement, probability, json.dumps(payload)),
        )
        conn.commit()


def fetch_history(user_id: int, limit: int = 100):
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT created_at, mode, movement, probability, input_json
            FROM predictions
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()

    entries = []
    for row in rows:
        payload = json.loads(row["input_json"] or "{}")
        if row["mode"] == "batch":
            summary = f"Batch upload ({payload.get('rows', 0)} rows)"
        else:
            summary = "Manual input"
        probability = row["probability"]
        entries.append(
            {
                "created_at": row["created_at"],
                "mode": row["mode"].title(),
                "movement": row["movement"],
                "probability": f"{probability * 100:.0f}" if probability is not None else None,
                "summary": summary,
            }
        )
    return entries


def compute_stats(user_id: int):
    history = fetch_history(user_id, limit=500)
    total = len(history)
    up = sum(1 for entry in history if entry["movement"] == "Up")
    down = sum(1 for entry in history if entry["movement"] == "Down")
    confidences = [
        float(entry["probability"]) for entry in history if entry["probability"] is not None
    ]
    avg_confidence = f"{(sum(confidences) / len(confidences)):.0f}" if confidences else "--"
    latest = history[0] if history else None
    return {
        "total": total,
        "up": up,
        "down": down,
        "avg_confidence": avg_confidence,
        "latest": latest,
    }


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def _predict_proba(model, X_scaled):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[:, 1]
        return proba
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_scaled)
        proba = 1.0 / (1.0 + np.exp(-scores))
        return proba
    return None


def _predict_labels(model, X_scaled, proba):
    if proba is not None:
        return (proba >= 0.5).astype(int)
    return model.predict(X_scaled)


def _validate_feature_frame(frame: pd.DataFrame):
    missing = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    frame = frame[FEATURE_NAMES].copy()
    if frame.isnull().any().any():
        raise ValueError("Input contains missing values.")
    try:
        frame = frame.astype(float)
    except ValueError as exc:
        raise ValueError("All feature values must be numeric.") from exc
    return frame


def _predict_dataframe(model_key: str, frame: pd.DataFrame):
    if SCALER is None:
        raise RuntimeError("Scaler failed to load. Check models/scaler.pkl")
    model = MODELS.get(model_key)
    if model is None:
        raise RuntimeError("Selected model failed to load. Check models folder.")

    frame = _validate_feature_frame(frame)
    X_scaled = SCALER.transform(frame)
    proba = _predict_proba(model, X_scaled)
    preds = _predict_labels(model, X_scaled, proba)

    result = frame.copy()
    result["prediction"] = preds
    if proba is not None:
        result["probability"] = proba
    return result


@app.route("/")
def home():
    if session.get("user_id"):
        return redirect(url_for("predict"))
    return render_template("home.html", active_page="home")


@app.route("/about")
def about():
    return render_template("about.html", active_page="about")


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("predict"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not username or not password:
            error = "Please enter both username and password."
        else:
            user = get_user_by_username(username)
            if not user or not check_password_hash(user["password_hash"], password):
                error = "Invalid username or password."
            else:
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                return redirect(url_for("predict"))
    return render_template("login.html", error=error, active_page="login")


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("predict"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not username or not password:
            error = "Please fill out all fields."
        elif password != confirm:
            error = "Passwords do not match."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        else:
            try:
                create_user(username, password)
                user = get_user_by_username(username)
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                return redirect(url_for("predict"))
            except sqlite3.IntegrityError:
                error = "Username already exists."
    return render_template("register.html", error=error, active_page="register")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    batch_records = None
    batch_columns = None
    batch_row_count = None
    error = None
    selected_model = DEFAULT_MODEL_KEY
    uploaded = request.files.get("csv_file")

    if request.method == "POST":
        try:
            if uploaded and uploaded.filename:
                frame = pd.read_csv(uploaded)
                batch_results = _predict_dataframe(selected_model, frame)
                batch_results["movement"] = batch_results["prediction"].map(
                    {1: "Up", 0: "Down"}
                )
                batch_row_count = len(batch_results)
                batch_results = batch_results.head(200)
                batch_columns = list(batch_results.columns)
                batch_records = batch_results.to_dict(orient="records")
                log_prediction(
                    session["user_id"],
                    "batch",
                    None,
                    None,
                    {"rows": batch_row_count},
                )
            else:
                values = {}
                for name in FEATURE_NAMES:
                    raw = request.form.get(name, "").strip()
                    if raw == "":
                        raise ValueError(f"Missing value for {name}.")
                    values[name] = float(raw)
                frame = pd.DataFrame([values], columns=FEATURE_NAMES)
                result_df = _predict_dataframe(selected_model, frame)
                movement = "Up" if int(result_df.loc[0, "prediction"]) == 1 else "Down"
                probability = (
                    float(result_df.loc[0, "probability"])
                    if "probability" in result_df
                    else None
                )
                result = {
                    "movement": movement,
                    "probability": probability,
                }
                log_prediction(
                    session["user_id"],
                    "manual",
                    movement,
                    probability,
                    values,
                )
        except Exception as exc:
            error = str(exc)

    return render_template(
        "predict.html",
        feature_names=FEATURE_NAMES,
        feature_meta=FEATURE_META,
        result=result,
        batch_records=batch_records,
        batch_columns=batch_columns,
        batch_row_count=batch_row_count,
        error=error,
        load_errors=LOAD_ERRORS,
        active_page="predict",
    )


@app.route("/insights")
@login_required
def insights():
    stats = compute_stats(session["user_id"])
    return render_template(
        "insights.html",
        stats={
            "total": stats["total"],
            "up": stats["up"],
            "down": stats["down"],
            "avg_confidence": stats["avg_confidence"],
        },
        latest=stats["latest"],
        active_page="insights",
    )


@app.route("/history")
@login_required
def history():
    history_entries = fetch_history(session["user_id"])
    return render_template(
        "history.html",
        history_entries=history_entries,
        active_page="history",
    )


if __name__ == "__main__":
    app.run(debug=True)
