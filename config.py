"""Shared paths and settings for SmartPly."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "ai4i2020.csv"
DATABASE = ROOT / "data" / "smartply.db"
MODEL = ROOT / "models" / "best_model.pkl"
REPORT = ROOT / "models" / "metrics.json"
SOURCE = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"

FEATURES = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
TARGET = "Machine failure"
TYPES = ["L", "M", "H"]
SEED = 42
MEDIUM = 0.25
HIGH = 0.50
MODEL_FORMAT = 1

if not 0 < MEDIUM < HIGH < 1:
    raise ValueError("Set risk thresholds so that 0 < MEDIUM < HIGH < 1.")
