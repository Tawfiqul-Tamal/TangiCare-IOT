"""Runtime ML inference for TangiCare-IoT ECG classification & personal data testing."""
from __future__ import annotations

import json
import os
from functools import lru_cache

import joblib
import numpy as np

from .features import CLASS_INFO, extract_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "tangicare_ecg_model.joblib")
META_PATH = os.path.join(BASE_DIR, "model_metadata.json")


@lru_cache(maxsize=1)
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run python ml/train_model.py first."
        )
    artifact = joblib.load(MODEL_PATH)
    meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return artifact, meta


def get_model_metadata() -> dict:
    _, meta = load_model()
    return meta


def generate_synthetic_ecg(
    bpm: float = 72.0,
    duration_s: float = 10.0,
    fs: float = 250.0,
    irregularity: float = 0.0,
    ectopic_prob: float = 0.0,
    noise: float = 0.03,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a realistic PQRST ECG waveform for simulation or vitals-only personal testing."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs))
    out = np.zeros(n_samples, dtype=np.float64)
    phase = 0.0
    factor = 1.0
    ectopic_beat = False
    for i in range(n_samples):
        step = (bpm * factor) / 60.0 / fs
        if phase + step >= 1.0:
            factor = 1.0 + rng.uniform(-irregularity, irregularity) if irregularity > 0 else 1.0
            ectopic_beat = bool(ectopic_prob > 0 and rng.random() < ectopic_prob)
        phase = (phase + step) % 1.0

        def g(m: float, s: float, a: float) -> float:
            return a * float(np.exp(-(((phase - m) / s) ** 2)))

        if ectopic_beat:
            # Premature wide ventricular-like QRS complex
            val = g(0.32, 0.035, 0.95) - g(0.42, 0.045, 0.55) + g(0.66, 0.08, -0.25)
        else:
            val = (
                g(0.18, 0.04, 0.12)
                + g(0.37, 0.012, -0.14)
                + g(0.40, 0.012, 1.0)
                + g(0.43, 0.014, -0.22)
                + g(0.68, 0.06, 0.28)
            )
        out[i] = val + float(rng.normal(0.0, noise))
    return out


def predict_ecg(
    samples: list[float] | np.ndarray | None,
    fs: float = 250.0,
    bpm: float | None = None,
    spo2: float | None = None,
    body_temp: float | None = None,
    irregular: bool = False,
) -> dict:
    """Classify an ECG waveform segment using the trained MIT-BIH ensemble model."""
    artifact, meta = load_model()
    pipeline = artifact["pipeline"]
    classes = artifact["classes"]

    used_synthetic = False
    if samples is None or len(samples) < 40:
        used_synthetic = True
        hr = float(bpm) if bpm is not None else 72.0
        irreg = 0.25 if irregular else 0.02
        ect = 0.22 if irregular else 0.0
        samples_arr = generate_synthetic_ecg(bpm=hr, duration_s=10.0, fs=fs, irregularity=irreg, ectopic_prob=ect, seed=42)
    else:
        samples_arr = np.asarray(samples, dtype=np.float64)

    feat_vec, sig_meta = extract_features(samples_arr, fs=fs)
    probs = pipeline.predict_proba(feat_vec.reshape(1, -1))[0]
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
    pred_cls = str(classes[int(np.argmax(probs))])
    conf = float(np.max(probs))

    # Physiological consistency guard: clean synthetic sinus signals at normal HR shouldn't false-trigger Q/F
    normal_prob = prob_map.get("N", 0.0)
    if sig_meta["ectopic_ratio"] < 0.08 and sig_meta["rr_cv"] < 0.08 and normal_prob >= 0.25:
        if pred_cls in ("F", "Q") and (conf - normal_prob) < 0.18:
            pred_cls = "N"
            conf = normal_prob

    info = CLASS_INFO.get(pred_cls, CLASS_INFO["N"])

    # Combine ECG ML risk with vital-sign context if vitals provided
    vital_flags = []
    vital_risk = 0
    if bpm is not None:
        if bpm >= 130 or bpm <= 40:
            vital_risk += 3
            vital_flags.append(f"Critical heart rate ({bpm:.0f} bpm)")
        elif 111 <= bpm <= 129 or 41 <= bpm <= 49:
            vital_risk += 2
            vital_flags.append(f"Abnormal heart rate ({bpm:.0f} bpm)")
        elif 100 <= bpm <= 110 or 50 <= bpm <= 59:
            vital_risk += 1
            vital_flags.append(f"Mildly elevated/low heart rate ({bpm:.0f} bpm)")
    if spo2 is not None:
        if spo2 < 90:
            vital_risk += 3
            vital_flags.append(f"Low SpO2 ({spo2:.0f}%)")
        elif spo2 < 93:
            vital_risk += 2
            vital_flags.append(f"Reduced SpO2 ({spo2:.0f}%)")
        elif spo2 < 95:
            vital_risk += 1
            vital_flags.append(f"Borderline SpO2 ({spo2:.0f}%)")
    if body_temp is not None:
        if body_temp >= 39.0 or body_temp <= 35.0:
            vital_risk += 2
            vital_flags.append(f"High/low body temp ({body_temp:.1f} C)")
        elif body_temp >= 38.0:
            vital_risk += 1
            vital_flags.append(f"Mild fever ({body_temp:.1f} C)")

    ml_risk_pts = info["risk_points"]
    total_pts = ml_risk_pts + vital_risk
    if (spo2 is not None and spo2 < 88) or total_pts >= 6 or (pred_cls == "V" and vital_risk >= 3):
        overall_level = "CRITICAL"
    elif total_pts >= 4 or (pred_cls in ("V", "F") and total_pts >= 3):
        overall_level = "WARNING"
    elif total_pts >= 2 or pred_cls in ("S", "F", "Q"):
        overall_level = "CAUTION"
    else:
        overall_level = "NORMAL"

    return {
        "predicted_class": pred_cls,
        "class_name": info["name"],
        "confidence": round(conf * 100.0, 1),
        "probabilities": {k: round(v * 100.0, 1) for k, v in prob_map.items()},
        "ml_severity": info["severity"],
        "ml_risk_points": ml_risk_pts,
        "overall_risk_level": overall_level,
        "overall_risk_points": total_pts,
        "summary": info["summary"],
        "vital_flags": vital_flags,
        "signal_features": sig_meta,
        "used_synthetic_ecg": used_synthetic,
        "model_accuracy": round(meta.get("test_accuracy_5class", 0.0) * 100.0, 1),
        "dataset_source": meta.get("dataset_source", "MIT-BIH Arrhythmia (GitHub)"),
    }
