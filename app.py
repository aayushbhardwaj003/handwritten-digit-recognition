"""Flask backend API and static frontend server for Handwritten Digit Recognition."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from tensorflow import keras

from utils.preprocessing import (
    EmptyCanvasError,
    TooManyDigitsError,
    array_to_base64_png,
    preprocess_multi_digit_image,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MLP_MODEL_PATH = MODELS_DIR / "mlp_model.keras"
METRICS_PATH = RESULTS_DIR / "metrics.json"
MAX_DIGITS = 6

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

_mlp_model: Optional[keras.Model] = None


def get_mlp_model() -> keras.Model:
    """Load and warm up the saved MLP model once."""
    global _mlp_model
    if _mlp_model is None:
        if not MLP_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained MLP model not found at '{MLP_MODEL_PATH}'. Run 'python train.py' first."
            )
        _mlp_model = keras.models.load_model(MLP_MODEL_PATH)
        _ = _mlp_model(np.zeros((1, 784), dtype=np.float32), training=False)
    return _mlp_model


@app.route("/")
def serve_index():
    """Serve the main frontend application."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/results/<path:filename>")
def serve_results(filename: str):
    """Serve generated evaluation plots from the results directory."""
    return send_from_directory(RESULTS_DIR, filename)


@app.route("/api/health", methods=["GET"])
def health_check():
    """Return backend, model, and metrics readiness status."""
    model_loaded = False
    error_message = None
    try:
        get_mlp_model()
        model_loaded = True
    except FileNotFoundError as exc:
        error_message = str(exc)
    except Exception as exc:
        error_message = f"Failed to load MLP model: {exc}"

    return jsonify(
        {
            "status": "ok" if model_loaded else "degraded",
            "model_loaded": model_loaded,
            "metrics_available": METRICS_PATH.exists(),
            "max_digits": MAX_DIGITS,
            "error": error_message,
        }
    )


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    """Return real evaluation metrics for MLP, SVM, and KNN."""
    if not METRICS_PATH.exists():
        return (
            jsonify(
                {
                    "error": "Evaluation metrics not found. Run 'python train.py' to train and evaluate models.",
                }
            ),
            404,
        )

    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return jsonify(data)
    except Exception as exc:
        return jsonify({"error": f"Failed to read metrics file: {exc}"}), 500


@app.route("/api/predict", methods=["POST"])
def predict_digit():
    """Segment up to 6 drawn digits and return MLP predictions and class probabilities."""
    payload = request.get_json(silent=True)
    if not payload or "image" not in payload:
        return (
            jsonify({"error": "Missing 'image' field in JSON request body.", "code": "BAD_REQUEST"}),
            400,
        )

    t_start = time.perf_counter()

    try:
        segments = preprocess_multi_digit_image(payload["image"], max_digits=MAX_DIGITS)
    except EmptyCanvasError as exc:
        return jsonify({"error": str(exc), "code": "EMPTY_CANVAS"}), 400
    except TooManyDigitsError as exc:
        return jsonify({"error": str(exc), "code": "TOO_MANY_DIGITS"}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400
    except Exception as exc:
        return jsonify({"error": f"Image preprocessing failed: {exc}", "code": "PREPROCESS_ERROR"}), 500

    try:
        model = get_mlp_model()
        batch_input = np.vstack([seg.flattened for seg in segments])
        probs_batch = np.asarray(model(batch_input, training=False), dtype=np.float64)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc), "code": "MODEL_NOT_FOUND"}), 503
    except Exception as exc:
        return jsonify({"error": f"Model inference failed: {exc}", "code": "INFERENCE_ERROR"}), 500

    digit_results = []
    predicted_chars = []
    confidences = []

    for idx, (seg, probs) in enumerate(zip(segments, probs_batch)):
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
        predicted_chars.append(str(pred))
        confidences.append(conf)
        digit_results.append(
            {
                "index": idx,
                "predicted_digit": pred,
                "confidence": round(conf, 6),
                "confidence_percent": round(conf * 100.0, 2),
                "probabilities": [round(float(p), 6) for p in probs],
                "processed_preview": array_to_base64_png(seg.normalized_2d),
            }
        )

    predicted_number = "".join(predicted_chars)
    avg_confidence = float(np.mean(confidences))
    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    first_digit = digit_results[0]

    return jsonify(
        {
            "predicted_number": predicted_number,
            "digit_count": len(digit_results),
            "digits": digit_results,
            "predicted_digit": first_digit["predicted_digit"],
            "confidence": round(avg_confidence, 6),
            "confidence_percent": round(avg_confidence * 100.0, 2),
            "probabilities": first_digit["probabilities"],
            "processed_preview": first_digit["processed_preview"],
            "latency_ms": latency_ms,
        }
    )


if __name__ == "__main__":
    try:
        get_mlp_model()
        print(f"Loaded MLP model from {MLP_MODEL_PATH}")
    except FileNotFoundError as exc:
        print(f"Warning: {exc}")

    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
