# TangiCare-IoT: Tangible-Interface Health Monitor with ML, PDF Report & SOS Alert
Developer: Md. Tawfiqul Islam Tamal | ID 23-52978-3 | CS, American International University-Bangladesh (AIUB)
Educational prototype - not a medical device.

## Features Implemented
- **GitHub MIT-BIH Arrhythmia ML Model (`backend/ml/`)**:
  - Trained on the compiled MIT-BIH Arrhythmia dataset from GitHub (`dhiah-dev/Dataset-Compiled-ECG-MIT-BIH-Arrhythmia`, 500 10-second ECG segments across 5 AAMI classes: `N`, `S`, `V`, `F`, `Q`).
  - Soft-Voting Ensemble (`RandomForest` + `ExtraTrees` + `GradientBoosting`) achieving **94.0% 5-class holdout test accuracy** and **96.0% Normal vs Arrhythmia accuracy**.
  - Interactive **ML & Personal Test Lab** in the dashboard (`backend/ml/test_personal_data.py` + `/api/ml/test-personal`) to test custom personal ECG CSV/numbers or personal vitals.
- **User Login & Timestamped Patient Database (`backend/db.py` / `tangicare.db`)**:
  - SQLite database storing user accounts (with Patient Code, Patient Phone Number, Relative Contact, Telegram/WhatsApp credentials), timestamped vital & ML records, alert logs, and generated reports.
  - Pre-seeded Demo Account: `patient1` / `tangicare123`.
- **Condition-Aware AI Assistant & Critical Dual Options (`backend/server.py`)**:
  - **NORMAL**: Explains current healthy readings and encourages hydration/routine monitoring.
  - **CAUTION (Mildly abnormal)**: Suggests **4-7-8 guided breathing meditation** (interactive timer in the dashboard) and **drinking water** before rechecking.
  - **WARNING / CRITICAL**: Shows **two simultaneous options**:
    - **OP-1**: Nearest Hospital & **On-Duty Doctor Right Now** (time-of-day shift roster + Haversine distance + Maps/Call/Hospitalize).
    - **OP-2**: AI Urgent Advice, stabilization check, and immediate SOS dispatch.
- **One-Click Health Report & PDF Export (`backend/pdf_report.py`)**:
  - Generates a downloadable PDF report containing Report ID, timestamp, Patient Name & **Phone Number**, Vitals, ML Class & Confidence, AI Advice, On-Duty Doctor & Nearest Hospital, and a **clickable Dashboard Button & URL** (`/?view=dashboard&patient=...&report=...`).
- **Critical No-Response SOS Alerts (Telegram / WhatsApp / Twilio SMS & Call)**:
  - If CRITICAL condition is not cancelled during the countdown, automatically dispatches SOS alerts via **Telegram Bot API**, **WhatsApp (CallMeBot / `wa.me` link)**, and/or **Twilio SMS & Voice Call**, and logs every dispatch in SQLite.

## Folders
- `dashboard/TangiCare_Dashboard.html` — Interactive multi-view glassmorphism web application (Live Monitor, ML & Personal Test Lab, Report & PDF, Nearest Hospitals & On-Duty Doctors, Patient DB & SOS Setup, Web Serial for ESP32).
- `backend/server.py` — Flask server unifying Auth, SQLite DB, ML Inference, Condition AI, Nearest Hospitals, PDF Generation, and SOS Alerts.
- `backend/ml/` — `features.py`, `train_model.py`, `inference.py`, `test_personal_data.py`, `data/mitbih_github.csv`, `tangicare_ecg_model.joblib`, `model_metadata.json`.
- `docs/`, `figures/`, `tinkered/` — Project proposal, wiring diagrams, and ESP32 prompt pack.

## Quick Start (Windows)
From `d:\HCI\TangiCare_Project\TangiCare_Project`:

```powershell
.\run.ps1
```

Or directly:
```powershell
backend\.venv\Scripts\python.exe backend\server.py
```

Then open `http://localhost:8000/`.

Optional environment variables:
- `TANGICARE_ADMIN_PASSWORD` (sets or updates the Admin password on startup; if unset, a random password is generated for a new Admin account)
- `TANGICARE_SECRET` (Flask session signing secret; if unset, a random secret is generated at startup)
- `ANTHROPIC_API_KEY` (optional LLM enhancement for AI assistant)
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` (free instant Telegram SOS alerts — also configurable by Admin in the UI)
- `CALLMEBOT_APIKEY` (free WhatsApp alerts — also configurable by Admin in the UI)
- `TWILIO_SID`, `TWILIO_TOKEN`, `TWILIO_FROM` (optional SMS & Voice Call)

## Cloud Deployment (24/7 Access from Any Device + Admin Lock)
1. Push `d:\HCI\TangiCare_Project\TangiCare_Project` to a **Private GitHub Repository** (so only you can push code updates).
2. Connect that private repo to **Render** (uses `render.yaml`) or **Railway** (uses `Procfile` / `Dockerfile`).
3. Set `TANGICARE_ADMIN_PASSWORD` and `TANGICARE_SECRET` in the host's Environment Variables.
4. Share your public HTTPS URL (e.g., `https://tangicare-iot.onrender.com`). Anyone on any phone/laptop can test simulations, ML personal data, PDF reports, and nearest hospitals without your laptop being on — while only **Admin** (`username: admin`) can change system/SOS settings or moderate/delete records.

### Vercel
In Vercel **Project Settings → Build and Deployment → Root Directory**, select the repository root (`.`), not `backend`. The root `pyproject.toml`, `requirements.txt`, and `vercel.json` then configure Vercel to load `backend/server.py`, install `backend/requirements.txt`, and bundle the dashboard assets. Add these environment variables in the Vercel project settings:
- `TANGICARE_ADMIN_PASSWORD` — choose a strong Admin password.
- `TANGICARE_SECRET` — set a long random value for Flask session signing.

Vercel's writable `/tmp` storage is temporary and instance-local, so SQLite data is not durable across instance replacements or deployments.
