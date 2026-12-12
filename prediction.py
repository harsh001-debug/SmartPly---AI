"""Validation and inference shared by the app and notebook."""
import hashlib
import json
import math
from numbers import Real

import joblib
import pandas as pd
import sklearn

from config import CSV, FEATURES, HIGH, MEDIUM, MODEL, MODEL_FORMAT, REPORT, TYPES


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(model_path=MODEL, report_path=REPORT, csv_path=CSV):
    """Read only artifacts produced by our own local training script."""
    if not all(path.exists() for path in (model_path, report_path, csv_path)):
        raise ValueError("The dataset, model or training report is missing.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("format") != MODEL_FORMAT or report.get("features") != FEATURES
            or report.get("sklearn") != sklearn.__version__
            or report.get("thresholds") != [MEDIUM, HIGH]
            or report.get("csv_hash") != file_hash(csv_path)
            or report.get("model_hash") != file_hash(model_path)):
        raise ValueError("Saved model, dataset or settings have changed.")
    return joblib.load(model_path), report


def risk_level(score):
    if score >= HIGH:
        return "High"
    if score >= MEDIUM:
        return "Medium"
    return "Low"


def predict(model, report, inputs):
    if inputs.get("Type") not in TYPES:
        raise ValueError("Select product type L, M or H.")
    for field in FEATURES[1:]:
        value = inputs.get(field)
        low, high = report["ranges"][field]
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"{field} must be between {low} and {high}.")
        if field in (FEATURES[3], FEATURES[5]) and value % 1 != 0:
            raise ValueError(f"{field} must be a whole number.")

    row = pd.DataFrame([inputs], columns=FEATURES)
    score = float(model.predict_proba(row)[0, 1])
    return {"score": score, "prediction": int(score >= HIGH),
            "risk": risk_level(score), "version": report["version"]}
