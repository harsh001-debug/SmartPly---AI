"""Train once from the terminal with python train_model.py."""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CSV, FEATURES, HIGH, MEDIUM, MODEL, MODEL_FORMAT, REPORT, SEED, TARGET
from data_processing import load_data
from database import init_database, save_model_info
from prediction import file_hash


def split_data(df):
    # Explicit allowlist keeps identifiers and failure-mode labels out of X.
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2,
                            stratify=df[TARGET], random_state=SEED)


def build_models():
    def preprocess(numeric):
        return ColumnTransformer([
            ("numbers", numeric, FEATURES[1:]),
            ("type", OneHotEncoder(), ["Type"]),
        ])

    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(
            preprocess(StandardScaler()),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        ),
        "Random Forest": make_pipeline(
            preprocess("passthrough"),
            RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=SEED),
        ),
    }


def compare_models(models, X, y):
    """Only training rows take part in model selection."""
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    validation = {}
    for name, model in models.items():
        f1, recall = [], []
        for train, valid in folds.split(X, y):
            model.fit(X.iloc[train], y.iloc[train])
            scores = model.predict_proba(X.iloc[valid])[:, 1]
            predicted = scores >= HIGH
            f1.append(f1_score(y.iloc[valid], predicted))
            recall.append(recall_score(y.iloc[valid], predicted))
        validation[name] = {"CV F1": float(np.mean(f1)), "CV Recall": float(np.mean(recall))}
    candidates = [name for name in models if name != "Dummy"]
    best = max(candidates, key=lambda n: (validation[n]["CV F1"], validation[n]["CV Recall"]))
    return best, validation


def evaluate(model, X, y):
    scores = model.predict_proba(X)[:, 1]
    predicted = scores >= HIGH
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    return {
        "metrics": {
            "Accuracy": accuracy_score(y, predicted),
            "Precision": precision_score(y, predicted, zero_division=0),
            "Recall": recall_score(y, predicted),
            "F1": f1_score(y, predicted),
            "ROC-AUC": roc_auc_score(y, scores),
        },
        "matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "roc": [fpr.tolist(), tpr.tolist()],
        "pr": [recall.tolist(), precision.tolist()],
        "risk_counts": {
            "Low": int(sum(scores < MEDIUM)),
            "Medium": int(sum((scores >= MEDIUM) & (scores < HIGH))),
            "High": int(sum(predicted)),
        },
    }


def train(df):
    X_train, X_test, y_train, y_test = split_data(df)
    models = build_models()
    selected, validation = compare_models(models, X_train, y_train)
    results = {}
    for name, model in models.items():
        # Refit on all training rows after cross-validation.
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)

    forest = models["Random Forest"]
    # The final columns are the one-hot encoded product types.
    weights = forest[-1].feature_importances_
    importance = dict(zip(FEATURES[1:], weights[:5]))
    importance["Type"] = weights[5:].sum()
    now = datetime.now(timezone.utc)
    report = {
        "format": MODEL_FORMAT, "sklearn": sklearn.__version__,
        "version": now.strftime("v%Y%m%d-%H%M%S-%f"),
        "trained_utc": now.isoformat(timespec="seconds"), "features": FEATURES,
        "thresholds": [MEDIUM, HIGH], "selected": selected,
        "train_size": len(X_train), "test_size": len(X_test),
        "ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in FEATURES[1:]},
        "validation": validation, "results": results, "importance": importance,
    }
    if selected == "Logistic Regression":
        logistic = models[selected]
        report["coefficients"] = dict(zip(logistic[0].get_feature_names_out(), logistic[-1].coef_[0]))
    return models[selected], report


def main():
    df = load_data()
    model, report = train(df)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL, compress=3)
    report.update(csv_hash=file_hash(CSV), model_hash=file_hash(MODEL))
    REPORT.write_text(json.dumps(report), encoding="utf-8")
    save_model_info(init_database(), report)
    print("Selected by validation F1:", report["selected"])
    for name, result in report["results"].items():
        print(name, report["validation"][name], result["metrics"])
        print(result["matrix"], result["risk_counts"])


if __name__ == "__main__":
    main()
