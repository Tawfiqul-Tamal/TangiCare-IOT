"""Shared ECG feature extraction for TangiCare-IoT (MIT-BIH 360 Hz & ESP32 250 Hz compatible)."""
from __future__ import annotations

import numpy as np
from scipy import signal, stats

TARGET_SAMPLES = 3600
TARGET_FS = 360.0

CLASS_INFO = {
    "N": {
        "name": "Normal Sinus / Non-Ectopic Beat",
        "severity": "NORMAL",
        "risk_points": 0,
        "summary": "Regular QRS morphology and stable beat-to-beat rhythm.",
    },
    "S": {
        "name": "Supraventricular Ectopic Beat",
        "severity": "CAUTION",
        "risk_points": 2,
        "summary": "Early atrial/junctional beats detected (irregular R-R spacing).",
    },
    "V": {
        "name": "Ventricular Ectopic Beat (PVC)",
        "severity": "CRITICAL",
        "risk_points": 3,
        "summary": "Wide/abnormal QRS morphology with premature ventricular activity.",
    },
    "F": {
        "name": "Fusion Beat",
        "severity": "WARNING",
        "risk_points": 2,
        "summary": "Hybrid ventricular-normal beat morphology detected.",
    },
    "Q": {
        "name": "Paced / Unclassified Beat",
        "severity": "WARNING",
        "risk_points": 2,
        "summary": "Atypical or paced beat pattern requiring clinician review.",
    },
}


def preprocess_ecg(samples: np.ndarray, fs: float = 360.0) -> np.ndarray:
    """Resample any ECG segment to 10s @ 360 Hz, remove baseline wander, and normalize."""
    arr = np.asarray(samples, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 20:
        return np.zeros(TARGET_SAMPLES, dtype=np.float64)

    # Tile short segments (e.g., 5s) smoothly to 10s if needed, or resample
    duration_s = arr.size / max(fs, 1.0)
    if duration_s < 8.0:
        reps = int(np.ceil(10.0 / max(duration_s, 0.5)))
        arr = np.tile(arr, reps)[: int(round(10.0 * fs))]

    if arr.size != TARGET_SAMPLES:
        x_old = np.linspace(0.0, 1.0, arr.size)
        x_new = np.linspace(0.0, 1.0, TARGET_SAMPLES)
        arr = np.interp(x_new, x_old, arr)

    # Band-pass / detrend: remove DC + slow baseline wander (< 0.5 Hz)
    arr = signal.detrend(arr, type="linear")
    try:
        sos = signal.butter(2, [0.5, 45.0], btype="bandpass", fs=TARGET_FS, output="sos")
        arr = signal.sosfiltfilt(sos, arr)
    except Exception:
        pass

    std = float(np.std(arr))
    if std < 1e-6:
        return np.zeros(TARGET_SAMPLES, dtype=np.float64)
    # Polarity alignment: ensure dominant R-peaks point upward
    if abs(np.percentile(arr, 1)) > abs(np.percentile(arr, 99)) * 1.15:
        arr = -arr
    return (arr - np.mean(arr)) / std


def detect_r_peaks(norm_sig: np.ndarray, fs: float = TARGET_FS) -> np.ndarray:
    """Detect R-peaks using Pan-Tompkins-inspired derivative energy + adaptive threshold."""
    if np.std(norm_sig) < 1e-5:
        return np.array([], dtype=int)
    diff_sq = np.diff(norm_sig, prepend=norm_sig[0]) ** 2
    win = max(3, int(0.08 * fs))
    ma = np.convolve(diff_sq, np.ones(win) / win, mode="same")
    prom = max(0.35, float(np.percentile(norm_sig, 95)) * 0.45)
    min_dist = int(0.28 * fs)  # refractory period ~280ms
    peaks, _ = signal.find_peaks(norm_sig, height=prom, distance=min_dist, prominence=0.3)
    if peaks.size < 3:
        peaks, _ = signal.find_peaks(ma, height=float(np.percentile(ma, 85)) * 0.4, distance=min_dist)
    return peaks


def extract_features(samples: np.ndarray, fs: float = 360.0) -> tuple[np.ndarray, dict]:
    """Extract 48 domain-specific ECG features + human-readable telemetry summary."""
    sig = preprocess_ecg(samples, fs=fs)
    d1 = np.diff(sig, prepend=sig[0])
    d2 = np.diff(d1, prepend=d1[0])

    # 1. Amplitude & derivative statistics (14)
    pcts = np.percentile(sig, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    iqr = float(pcts[5] - pcts[3])
    skew_v = float(stats.skew(sig)) if np.std(sig) > 1e-6 else 0.0
    kurt_v = float(stats.kurtosis(sig)) if np.std(sig) > 1e-6 else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(sig)))))
    d1_rms = float(np.sqrt(np.mean(d1 ** 2)))
    d2_rms = float(np.sqrt(np.mean(d2 ** 2)))

    # 2. R-peak & HRV features (10)
    peaks = detect_r_peaks(sig, TARGET_FS)
    if peaks.size >= 3:
        rr_ms = np.diff(peaks) / TARGET_FS * 1000.0
        valid_rr = rr_ms[(rr_ms >= 280) & (rr_ms <= 2200)]
        if valid_rr.size < 2:
            valid_rr = rr_ms
        mean_rr = float(np.mean(valid_rr))
        med_rr = float(np.median(valid_rr))
        sdnn = float(np.std(valid_rr))
        rmssd = float(np.sqrt(np.mean(np.diff(valid_rr) ** 2))) if valid_rr.size >= 2 else 0.0
        pnn50 = float(np.mean(np.abs(np.diff(valid_rr)) > 50.0)) if valid_rr.size >= 2 else 0.0
        rr_cv = sdnn / max(mean_rr, 1.0)
        ectopic_ratio = float(np.mean((valid_rr < 0.80 * med_rr) | (valid_rr > 1.25 * med_rr)))
        est_bpm = float(np.clip(60000.0 / max(med_rr, 250.0), 30.0, 220.0))
        peak_amps = sig[peaks]
        amp_cv = float(np.std(peak_amps) / max(np.mean(np.abs(peak_amps)), 1e-3))
        min_max_rr = float(np.min(valid_rr) / max(np.max(valid_rr), 1.0))
    else:
        mean_rr, sdnn, rmssd, pnn50, rr_cv = 833.0, 0.0, 0.0, 0.0, 0.0
        ectopic_ratio, est_bpm, amp_cv, min_max_rr = 0.0, 72.0, 0.0, 1.0

    # 3. Beat-averaged morphology template (16 bins + beat consistency)
    pre_n = int(0.20 * TARGET_FS)
    post_n = int(0.35 * TARGET_FS)
    beats = []
    for pk in peaks:
        if pk - pre_n >= 0 and pk + post_n <= sig.size:
            beats.append(sig[pk - pre_n : pk + post_n])
    if len(beats) >= 2:
        beats_arr = np.asarray(beats)
        # Resample each beat to 16 bins
        template = np.mean(beats_arr, axis=0)
        bins = np.array_split(template, 16)
        beat_bins = np.array([float(np.mean(b)) for b in bins])
        beat_var = float(np.mean(np.std(beats_arr, axis=0)))
        qrs_width_ratio = float(np.mean(np.abs(template[len(template)//4 : len(template)//2]) > 0.5))
    else:
        beat_bins = np.zeros(16, dtype=np.float64)
        beat_var = 0.0
        qrs_width_ratio = 0.0

    # 4. Frequency-domain PSD features (7)
    freqs, psd = signal.welch(sig, fs=TARGET_FS, nperseg=min(512, sig.size))
    total_p = float(np.sum(psd)) + 1e-12
    def band_ratio(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs < f_hi)
        return float(np.sum(psd[m]) / total_p)

    b_low = band_ratio(0.5, 4.0)
    b_mid = band_ratio(4.0, 12.0)
    b_qrs = band_ratio(12.0, 25.0)
    b_hi = band_ratio(25.0, 45.0)
    p_norm = psd / total_p + 1e-12
    spec_ent = float(-np.sum(p_norm * np.log2(p_norm)) / np.log2(p_norm.size))
    dom_freq = float(freqs[int(np.argmax(psd))])
    hf_qrs_ratio = b_hi / max(b_qrs, 1e-4)

    feat_vec = np.concatenate([
        pcts,
        [iqr, skew_v, kurt_v, zcr, d1_rms, d2_rms],
        [mean_rr, sdnn, rmssd, pnn50, rr_cv, ectopic_ratio, est_bpm, amp_cv, min_max_rr],
        beat_bins,
        [beat_var, qrs_width_ratio],
        [b_low, b_mid, b_qrs, b_hi, spec_ent, dom_freq, hf_qrs_ratio],
    ]).astype(np.float64)
    feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=0.0, neginf=0.0)

    meta = {
        "estimated_bpm": round(est_bpm, 1),
        "rmssd_ms": round(rmssd, 1),
        "sdnn_ms": round(sdnn, 1),
        "rr_cv": round(rr_cv, 3),
        "ectopic_ratio": round(ectopic_ratio, 3),
        "r_peaks_detected": int(peaks.size),
        "beat_variability": round(beat_var, 3),
        "qrs_band_power": round(b_qrs, 3),
    }
    return feat_vec, meta


FEATURE_NAMES = (
    [f"pct_{p}" for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)]
    + ["iqr", "skew", "kurtosis", "zcr", "d1_rms", "d2_rms"]
    + ["mean_rr", "sdnn", "rmssd", "pnn50", "rr_cv", "ectopic_ratio", "est_bpm", "amp_cv", "min_max_rr"]
    + [f"beat_bin_{i}" for i in range(16)]
    + ["beat_var", "qrs_width_ratio"]
    + ["psd_0.5_4", "psd_4_12", "psd_12_25", "psd_25_45", "spectral_entropy", "dom_freq", "hf_qrs_ratio"]
)
