"""Train TangiCare-IoT ECG Arrhythmia ML model on MIT-BIH dataset sourced from GitHub."""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import CLASS_INFO, FEATURE_NAMES, extract_features

GITHUB_DATASET_URL = (
    "https://raw.githubusercontent.com/dhiah-dev/Dataset-Compiled-ECG-MIT-BIH-Arrhythmia/"
    "main/Compiled-ECG-MIT-BIH-Arrhytmia.csv"
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "mitbih_github.csv")
MODEL_PATH = os.path.join(BASE_DIR, "tangicare_ecg_model.joblib")
META_PATH = os.path.join(BASE_DIR, "model_metadata.json")


def ensure_dataset(path: str = DATA_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print(f"Downloading MIT-BIH dataset from GitHub: {GITHUB_DATASET_URL}")
        urllib.request.urlretrieve(GITHUB_DATASET_URL, path)
    return path


def train() -> dict:
    csv_path = ensure_dataset()
    print(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    signals = df.iloc[:, :-1].values.astype(np.float64)
    labels = df.iloc[:, -1].astype(str).values

    print(f"Extracting features for {len(signals)} ECG segments (10s @ 360 Hz)...")
    X = np.vstack([extract_features(row, fs=360.0)[0] for row in signals])
    y = labels

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=300, max_depth=16, random_state=42, n_jobs=-1)
    et = ExtraTreesClassifier(n_estimators=300, max_depth=18, random_state=42, n_jobs=-1)
    gb = GradientBoostingClassifier(n_estimators=180, learning_rate=0.06, max_depth=4, random_state=42)

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("et", et), ("gb", gb)],
        voting="soft",
        weights=[2, 2, 2],
    )
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", ensemble)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_f1 = float(f1_score(y_test, y_pred, average="macro"))
    classes = sorted(list(set(y)))
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()
    report_dict = classification_report(y_test, y_pred, labels=classes, output_dict=True)

    # Also compute binary Normal (N) vs Arrhythmia (S/V/F/Q) accuracy
    y_test_bin = np.where(y_test == "N", "Normal", "Arrhythmia")
    y_pred_bin = np.where(y_pred == "N", "Normal", "Arrhythmia")
    bin_acc = float(accuracy_score(y_test_bin, y_pred_bin))

    # Refit on full dataset? Keep train-evaluated metrics, then fit final deployment model on all 500 records
    final_pipe = Pipeline([("scaler", StandardScaler()), ("clf", ensemble)])
    final_pipe.fit(X, y)

    # Feature importance from RandomForest inside fitted pipeline
    fitted_rf = final_pipe.named_steps["clf"].named_estimators_["rf"]
    importances = sorted(
        zip(FEATURE_NAMES, fitted_rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    artifact = {
        "pipeline": final_pipe,
        "classes": classes,
        "feature_names": FEATURE_NAMES,
        "class_info": CLASS_INFO,
    }
    joblib.dump(artifact, MODEL_PATH)

    metadata = {
        "model_name": "TangiCare Soft-Voting Ensemble (RF + ExtraTrees + GradientBoosting)",
        "dataset_source": "GitHub - Compiled MIT-BIH Arrhythmia (dhiah-dev/Dataset-Compiled-ECG-MIT-BIH-Arrhythmia)",
        "dataset_url": GITHUB_DATASET_URL,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_records": int(len(df)),
        "samples_per_record": int(signals.shape[1]),
        "sampling_rate_hz": 360,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv_5fold_accuracy_mean": round(float(np.mean(cv_scores)), 4),
        "cv_5fold_accuracy_std": round(float(np.std(cv_scores)), 4),
        "test_accuracy_5class": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_binary_normal_vs_arrhythmia_acc": round(bin_acc, 4),
        "classes": classes,
        "class_counts": {str(k): int(v) for k, v in df.iloc[:, -1].value_counts().items()},
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "top_features": [{"feature": f, "importance": round(float(imp), 4)} for f, imp in importances],
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n5-Fold CV Accuracy: {metadata['cv_5fold_accuracy_mean']*100:.2f}% (+/- {metadata['cv_5fold_accuracy_std']*100:.2f}%)")
    print(f"Holdout Test Accuracy (5-class N/S/V/F/Q): {test_acc*100:.2f}% | Macro F1: {test_f1*100:.2f}%")
    print(f"Binary Normal vs Arrhythmia Accuracy: {bin_acc*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=classes))
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved metadata -> {META_PATH}")
    return metadata


if __name__ == "__main__":
    train()
