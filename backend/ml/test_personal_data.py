"""Personal ECG & vital-sign test suite for verifying the trained GitHub MIT-BIH model."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ml.inference import generate_synthetic_ecg, predict_ecg  # noqa: E402


def run_personal_tests() -> list[dict]:
    """Run standardized personal-data test cases (resting, mild stress, ectopic/critical, plus MIT-BIH holdout sample)."""
    cases = [
        {
            "case": "Personal Sample 1 - Resting Normal (72 bpm, SpO2 98%, 36.7 C)",
            "bpm": 72,
            "spo2": 98,
            "body_temp": 36.7,
            "irregular": False,
            "samples": generate_synthetic_ecg(bpm=72, duration_s=10.0, fs=250.0, irregularity=0.02, noise=0.02, seed=101),
            "fs": 250.0,
        },
        {
            "case": "Personal Sample 2 - Mild Stress / Post-Walk (106 bpm, SpO2 94%, 37.6 C)",
            "bpm": 106,
            "spo2": 94,
            "body_temp": 37.6,
            "irregular": False,
            "samples": generate_synthetic_ecg(bpm=106, duration_s=10.0, fs=250.0, irregularity=0.04, noise=0.03, seed=102),
            "fs": 250.0,
        },
        {
            "case": "Personal Sample 3 - Irregular Ectopic Beats (138 bpm, SpO2 89%, 38.8 C)",
            "bpm": 138,
            "spo2": 89,
            "body_temp": 38.8,
            "irregular": True,
            "samples": generate_synthetic_ecg(bpm=138, duration_s=10.0, fs=250.0, irregularity=0.28, ectopic_prob=0.30, noise=0.04, seed=103),
            "fs": 250.0,
        },
    ]

    # Also test a real personal-like unseen ECG segment from MIT-BIH Class V & Class N
    csv_path = os.path.join(os.path.dirname(__file__), "data", "mitbih_github.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        n_row = df[df["label"] == "N"].iloc[12, :-1].values.astype(np.float64)
        v_row = df[df["label"] == "V"].iloc[12, :-1].values.astype(np.float64)
        cases.append({
            "case": "Real MIT-BIH Recording - Subject N#12 (360 Hz)",
            "bpm": 74,
            "spo2": 98,
            "body_temp": 36.8,
            "irregular": False,
            "samples": n_row,
            "fs": 360.0,
        })
        cases.append({
            "case": "Real MIT-BIH Recording - Subject V#12 (Ventricular Ectopic, 360 Hz)",
            "bpm": 115,
            "spo2": 91,
            "body_temp": 37.4,
            "irregular": True,
            "samples": v_row,
            "fs": 360.0,
        })

    results = []
    for c in cases:
        res = predict_ecg(
            samples=c["samples"],
            fs=c["fs"],
            bpm=c["bpm"],
            spo2=c["spo2"],
            body_temp=c["body_temp"],
            irregular=c["irregular"],
        )
        results.append({"case": c["case"], **res})
    return results


if __name__ == "__main__":
    print("=== TangiCare-IoT Personal Data Verification ===")
    for r in run_personal_tests():
        print(
            f"- {r['case']}\n"
            f"  -> ML Class: {r['predicted_class']} ({r['class_name']}) | Confidence: {r['confidence']}% | "
            f"Overall Risk: {r['overall_risk_level']} ({r['overall_risk_points']} pts)\n"
            f"  -> Est. BPM: {r['signal_features']['estimated_bpm']} | RMSSD: {r['signal_features']['rmssd_ms']} ms"
        )
