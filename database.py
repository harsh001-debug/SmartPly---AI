"""Small, local SQLite store. All values use SQL parameters."""
import json

import pandas as pd
from sqlalchemy import create_engine, text

from config import DATABASE, FEATURES


def init_database(path=DATABASE):
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}")
    with engine.begin() as db:
        db.execute(text("""
            CREATE TABLE IF NOT EXISTS model_info (
                version TEXT PRIMARY KEY, trained_utc TEXT, algorithm TEXT,
                training_rows INTEGER, metrics TEXT
            )
        """))
        db.execute(text("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY, created_utc TEXT DEFAULT CURRENT_TIMESTAMP,
                product_type TEXT, air_k REAL, process_k REAL, rpm INTEGER,
                torque_nm REAL, wear_min INTEGER, score REAL,
                risk TEXT, prediction INTEGER, version TEXT
            )
        """))
    return engine


def save_model_info(engine, report):
    name = report["selected"]
    with engine.begin() as db:
        db.execute(text("""
            INSERT OR IGNORE INTO model_info VALUES
            (:version, :trained, :algorithm, :rows, :metrics)
        """), dict(version=report["version"], trained=report["trained_utc"],
                   algorithm=name, rows=report["train_size"],
                   metrics=json.dumps(report["results"][name]["metrics"])))


def save_prediction(engine, inputs, result):
    columns = ["product_type", "air_k", "process_k", "rpm", "torque_nm", "wear_min"]
    values = {column: inputs[field] for column, field in zip(columns, FEATURES)}
    with engine.begin() as db:
        db.execute(text("""
            INSERT INTO prediction_history
            (product_type, air_k, process_k, rpm, torque_nm, wear_min,
             score, risk, prediction, version)
            VALUES (:product_type, :air_k, :process_k, :rpm, :torque_nm,
                    :wear_min, :score, :risk, :prediction, :version)
        """), {**values, **result})


def get_history(engine):
    return pd.read_sql("SELECT * FROM prediction_history ORDER BY id DESC", engine)
