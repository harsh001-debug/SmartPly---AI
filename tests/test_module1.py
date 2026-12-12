"""Run with python -m pytest -q from the project folder."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from config import CSV, FEATURES, HIGH, MEDIUM, TARGET
from data_processing import load_data, validate_data
from database import get_history, init_database, save_model_info, save_prediction
from prediction import file_hash, load_model, predict, risk_level
from train_model import split_data, train


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def trained(data):
    return train(data)


def test_csv_and_split(data):
    assert len(data) == 10000
    assert data[TARGET].sum() == 339
    X, test, y, test_y = split_data(data)
    assert len(X) == 8000 and len(test) == 2000
    assert set(X.index).isdisjoint(test.index)
    assert abs(y.mean() - test_y.mean()) < 0.001
    assert list(X) == FEATURES
    assert set(X).isdisjoint(["Product ID", "UDI", TARGET, "TWF", "HDF", "PWF", "OSF", "RNF"])


def test_validation(data):
    for bad in (data.head(0), data.drop(columns=["Type"]), pd.concat([data, data.head(1)]),
                data.assign(Type="Z"), data.assign(**{"Torque [Nm]": "abc"}),
                data.assign(**{"Tool wear [min]": -1}), data.assign(**{TARGET: 0})):
        with pytest.raises(ValueError):
            validate_data(bad)
    missing = data.copy()
    missing.loc[3, FEATURES[1]] = np.nan
    with pytest.raises(ValueError, match="Missing values"):
        validate_data(missing)


def test_training(data, trained):
    model, report = trained
    assert report["selected"] in ("Random Forest", "Logistic Regression")
    assert sum(report["importance"].values()) == pytest.approx(1)
    for result in report["results"].values():
        assert np.sum(result["matrix"]) == report["test_size"]
        assert sum(result["risk_counts"].values()) == report["test_size"]
        assert all(0 <= v <= 1 for v in result["metrics"].values())
    _, test, _, y = split_data(data)
    predicted = model.predict_proba(test)[:, 1] >= HIGH
    counts = report["results"][report["selected"]]["matrix"]
    assert counts[1][0] == ((y == 1) & ~predicted).sum()


def test_thresholds():
    assert risk_level(0) == "Low"
    assert risk_level(MEDIUM) == "Medium"
    assert risk_level(HIGH) == "High"
    assert risk_level(1) == "High"


def sample():
    return dict(zip(FEATURES, ["L", 300., 310., 1500, 40., 100]))


@pytest.mark.parametrize("field,value", [
    ("Type", "X"), (FEATURES[1], None), (FEATURES[2], np.nan),
    (FEATURES[3], 1500.5), (FEATURES[4], 5000), (FEATURES[5], -1),
])
def test_invalid_inputs(trained, field, value):
    with pytest.raises(ValueError):
        predict(*trained, {**sample(), field: value})


def test_reload(trained, tmp_path):
    model, report = trained
    path, info = tmp_path / "model.pkl", tmp_path / "report.json"
    with pytest.raises(ValueError, match="missing"):
        load_model(path, info)
    joblib.dump(model, path)
    info.write_text(json.dumps(dict(report, csv_hash=file_hash(CSV), model_hash=file_hash(path))))
    restored = load_model(path, info)
    assert predict(*restored, sample()) == predict(*trained, sample())
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="changed"):
        load_model(path, info)


def test_database(trained, tmp_path):
    engine = init_database(tmp_path / "test.db")
    assert get_history(engine).empty
    for _ in range(2):
        save_model_info(engine, trained[1])
    with engine.connect() as db:
        assert db.scalar(text("SELECT COUNT(*) FROM model_info")) == 1
    result = predict(*trained, sample())
    save_prediction(engine, sample(), result)
    records = get_history(engine)
    assert len(records) == 1
    assert records.loc[0, "score"] == result["score"]
    assert records.loc[0, "version"] == result["version"]
    engine.dispose()
