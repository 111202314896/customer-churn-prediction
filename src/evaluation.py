import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def score_classifier(model, X_test, y_test) -> dict:
    """Menghitung metrik klasifikasi utama."""
    prediction = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1_score": f1_score(y_test, prediction, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, prediction),
    }


def pack_score_row(scenario: str, model_name: str, score: dict) -> dict:
    """Mengubah hasil evaluasi menjadi satu baris tabel."""
    matrix = np.asarray(score["confusion_matrix"])
    return {
        "scenario": scenario,
        "model": model_name,
        "accuracy": round(score["accuracy"], 4),
        "precision": round(score["precision"], 4),
        "recall": round(score["recall"], 4),
        "f1_score": round(score["f1_score"], 4),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def run_model_batch(scenario: str, estimators: dict, X_train, X_test, y_train, y_test):
    """Melatih beberapa estimator dan mengembalikan tabel metrik."""
    fitted = {}
    rows = []
    detail = {}

    for name, model in estimators.items():
        model.fit(X_train, y_train)
        metric = score_classifier(model, X_test, y_test)
        fitted[name] = model
        detail[name] = metric
        rows.append(pack_score_row(scenario, name, metric))

        print(f"\n{scenario} | {name}")
        print(f"Accuracy : {metric['accuracy']:.4f}")
        print(f"Precision: {metric['precision']:.4f}")
        print(f"Recall   : {metric['recall']:.4f}")
        print(f"F1-score : {metric['f1_score']:.4f}")
        print("Confusion matrix:")
        print(metric["confusion_matrix"])

    return pd.DataFrame(rows), fitted, detail