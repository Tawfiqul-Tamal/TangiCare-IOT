"""TangiCare-IoT unified backend: Auth, SQLite Records, MIT-BIH ML, Condition AI, PDF Reports, Nearest Hospitals, Telegram/WhatsApp/Twilio SOS.
Run:  python server.py
Educational prototype - not a medical device."""
from __future__ import annotations

import logging
import os
import re
import secrets
import sys
import urllib.parse
from typing import Any

import requests
from flask import Flask, Response, jsonify, request, send_from_directory, session
from pydantic import BaseModel, ValidationError
from werkzeug.middleware.proxy_fix import ProxyFix

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import db
from hospitals import find_nearest_hospitals
from ml.inference import get_model_metadata, predict_ecg
from ml.test_personal_data import run_personal_tests
from pdf_report import build_report_pdf

log = logging.getLogger("tangicare")
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
app.secret_key = os.getenv("TANGICARE_SECRET") or secrets.token_hex(32)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
DASHBOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dashboard"))

db.init_db()


class Vitals(BaseModel):
    level: str = "NORMAL"
    bpm: float = 72
    spo2: float = 97
    body_temp: float = 36.7
    room_temp: float = 28
    humidity: float = 60
    rhythm_points: int = 0
    hrv_rmssd: float = 0.0
    ml_class: str = "N"
    ml_confidence: float = 0.0
    lang: str = "en"
    question: str = ""
    to: str = ""
    name: str = ""
    time: str = ""
    lat: float | None = None
    lng: float | None = None
    preset: str = "kuratoli_aiub"
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    callmebot_apikey: str = ""
    reason: str = "CRITICAL_NO_RESPONSE"


BLOCK = re.compile(r"\b(mg|ml|dose|dosage|tablet|capsule|paracetamol|aspirin|antibiotic|diagnos\w*)\b", re.I)
SYSTEM = (
    "You are the health assistant of an educational home heart-monitoring prototype (TangiCare-IoT). "
    "Give a calm, clear response in plain language: explain what the readings show. "
    "If NORMAL: confirm healthy status and hydration/rest. "
    "If CAUTION (mildly abnormal): suggest guided deep breathing/meditation and drinking a glass of water, then rechecking. "
    "If WARNING or CRITICAL: warn clearly, advise seeking immediate medical help, and mention consulting the on-duty doctor at the nearest hospital. "
    "Never diagnose or name medicines/doses. Reply in the requested language (en or bn). Maximum 80 words."
)


def current_user() -> dict | None:
    uid = session.get("user_id")
    if not uid:
        return None
    return db.get_user_by_id(int(uid))


def is_admin(user: dict | None = None) -> bool:
    u = user if user is not None else current_user()
    return bool(u and u.get("role") == "admin")


def redact_user(u: dict | None) -> dict | None:
    if not u:
        return None
    d = dict(u)
    if d.get("role") != "admin":
        d["telegram_bot_token"] = "configured" if d.get("telegram_bot_token") else ""
        d["callmebot_apikey"] = "configured" if d.get("callmebot_apikey") else ""
    return d


def condition_feedback(v: Vitals, nearest_info: dict | None = None) -> dict:
    """Build condition-aware structured AI feedback (Normal / Mild Meditation+Water / Critical Dual Options)."""
    lv = v.level.upper()
    bn = v.lang == "bn"
    top_hosp = (nearest_info or {}).get("hospitals", [None])[0]

    if lv == "POOR":
        text = (
            "সেন্সরের সিগন্যাল দুর্বল। ইলেকট্রোড ও আঙুলের SpO2 সেন্সর ঠিকমতো লাগানো আছে কিনা পরীক্ষা করুন।"
            if bn
            else "The sensor signal is poor. Please check electrode placement and keep your finger steady on the SpO2 sensor."
        )
        actions = ["Check ECG electrode contact", "Keep finger steady on MAX30102"]
    elif lv == "NORMAL":
        text = (
            f"আপনার অবস্থা স্বাভাবিক আছে (হৃদস্পন্দন {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%, তাপমাত্রা {v.body_temp:.1f}°C)। নিয়মিত পানি পান করুন ও বিশ্রাম নিন।"
            if bn
            else f"Your condition looks normal (HR {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%, Temp {v.body_temp:.1f}°C). Rhythm is stable—keep staying hydrated and relaxed."
        )
        actions = ["Maintain regular hydration", "Continue routine monitoring"]
    elif lv == "CAUTION":
        text = (
            f"আপনার রিডিং কিছুটা স্বাভাবিকের বাইরে (HR {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%)। অনুগ্রহ করে বসে পড়ুন, এক গ্লাস পানি পান করুন এবং ৪-৭-৮ শ্বাস-প্রশ্বাস মেডিটেশন করুন।"
            if bn
            else f"Mild abnormality detected (HR {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%). Sit comfortably, drink a glass of water, and try a 2-minute 4-7-8 breathing meditation before rechecking."
        )
        actions = ["Drink a glass of water", "Start 4-7-8 guided breathing meditation", "Sit & rest for 3 minutes, then recheck"]
    elif lv == "WARNING":
        doc_line = (
            f" এখন ডিউটিতে আছেন {top_hosp['on_duty_doctor']['name']} ({top_hosp['name']}, {top_hosp['distance_km']} km দূরে)।"
            if (bn and top_hosp)
            else f" On duty now: {top_hosp['on_duty_doctor']['name']} at {top_hosp['name']} ({top_hosp['distance_km']} km away)."
            if top_hosp
            else ""
        )
        text = (
            f"সতর্কতা: রিডিং কিছুক্ষণ ধরে অস্বাভাবিক (HR {v.bpm:.0f}, SpO2 {v.spo2:.0f}%)। বিশ্রাম নিন; অবস্থা ঠিক না হলে দ্রুত ডাক্তারের সাথে যোগাযোগ করুন।{doc_line}"
            if bn
            else f"Warning: Readings remain abnormal (HR {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%). Stop exertion immediately. If readings do not stabilize, contact an on-duty doctor.{doc_line}"
        )
        actions = ["Stop all physical activity", "Try calm breathing & monitor for 2 min", "Contact on-duty doctor if not stabilizing"]
    else:  # CRITICAL
        doc_line = (
            f" নিকটস্থ হাসপাতাল: {top_hosp['name']} ({top_hosp['distance_km']} km) — এখন ডিউটিতে: {top_hosp['on_duty_doctor']['name']} ({top_hosp['on_duty_doctor']['phone']})।"
            if (bn and top_hosp)
            else f" Nearest hospital: {top_hosp['name']} ({top_hosp['distance_km']} km) — On-duty now: {top_hosp['on_duty_doctor']['name']} ({top_hosp['on_duty_doctor']['phone']})."
            if top_hosp
            else ""
        )
        text = (
            f"জরুরি অবস্থা (CRITICAL)! HR {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%। দ্রুত চিকিৎসা সহায়তা নিন বা হাসপাতালে যান।{doc_line} সাড়া না দিলে আত্মীয়কে Telegram/WhatsApp/SMS অ্যালার্ট পাঠানো হবে।"
            if bn
            else f"CRITICAL condition detected (HR {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%, Temp {v.body_temp:.1f}°C). Seek urgent medical care or hospitalize now.{doc_line} If unresponsive, an SOS alert will be sent to your relative."
        )
        actions = [
            "OP-1: Contact On-Duty Doctor / Head to Nearest ER",
            "OP-2: Follow Urgent AI Stabilization Guidance",
            "Cancel countdown ONLY if you are safe & conscious",
        ]

    return {
        "level": lv,
        "text": text,
        "actions": actions,
        "suggest_meditation": lv == "CAUTION",
        "suggest_hydration": lv in ("NORMAL", "CAUTION"),
        "show_dual_critical_options": lv in ("WARNING", "CRITICAL"),
        "nearest_hospital": top_hosp,
    }


def llm(prompt: str) -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic

        r = anthropic.Anthropic(api_key=key).messages.create(
            model=os.getenv("TANGICARE_MODEL", "claude-sonnet-5-5"),
            max_tokens=250,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        return r.content[0].text.strip()
    except Exception as e:
        log.warning("LLM failed, using condition template: %s", e)
        return None


def safe(text: str, fallback_text: str, level: str) -> str:
    if BLOCK.search(text):
        text = fallback_text
    if level in ("WARNING", "CRITICAL") and "doctor" not in text.lower() and "medical" not in text.lower() and "ডাক্তার" not in text:
        text += " Please contact a doctor or nearest hospital immediately."
    return text + " (Prototype only, not a medical device.)"


def ctx(v: Vitals) -> str:
    return (
        f"Level {v.level}; heart rate {v.bpm:.0f} bpm; SpO2 {v.spo2:.0f}%; body temperature {v.body_temp:.1f} C; "
        f"room {v.room_temp:.1f} C, {v.humidity:.0f}% humidity; ML class {v.ml_class} ({v.ml_confidence:.0f}%); "
        f"rhythm points {v.rhythm_points}; language {v.lang}."
    )


@app.get("/")
def dashboard():
    return send_from_directory(DASHBOARD_DIR, "TangiCare_Dashboard.html")


@app.get("/manifest.json")
def manifest():
    return send_from_directory(DASHBOARD_DIR, "manifest.json")


@app.get("/health")
def health():
    return jsonify(
        {
            "ok": True,
            "llm": bool(os.getenv("ANTHROPIC_API_KEY")),
            "sms": all(os.getenv(name) for name in ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM")),
            "telegram": bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID")),
            "ml_loaded": True,
        }
    )


@app.errorhandler(ValidationError)
def handle_validation_error(exc):
    return jsonify({"detail": exc.errors()}), 422


def read_vitals() -> Vitals:
    return Vitals(**(request.get_json() or {}))


# -------------------- AUTH & PROFILE --------------------
@app.post("/api/auth/register")
def api_register():
    body = request.get_json() or {}
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", "")).strip()
    full_name = str(body.get("full_name", "")).strip() or username
    if len(username) < 3 or len(password) < 4:
        return jsonify({"error": "Username (>=3 chars) and password (>=4 chars) are required."}), 400
    try:
        user = db.create_user(
            username=username,
            password=password,
            full_name=full_name,
            phone=str(body.get("phone", "")),
            relative_name=str(body.get("relative_name", "")),
            relative_phone=str(body.get("relative_phone", "")),
            telegram_bot_token=str(body.get("telegram_bot_token", "")),
            telegram_chat_id=str(body.get("telegram_chat_id", "")),
            callmebot_apikey=str(body.get("callmebot_apikey", "")),
        )
    except Exception as exc:
        return jsonify({"error": f"Username already exists or invalid data ({exc})."}), 409
    session["user_id"] = user["id"]
    return jsonify({"user": user})


@app.post("/api/auth/login")
def api_login():
    body = request.get_json() or {}
    user = db.authenticate_user(str(body.get("username", "")), str(body.get("password", "")))
    if not user:
        return jsonify({"error": "Invalid username or password."}), 401
    session["user_id"] = user["id"]
    return jsonify({"user": redact_user(user)})


@app.post("/api/auth/logout")
def api_logout():
    session.pop("user_id", None)
    return jsonify({"ok": True})


@app.get("/api/auth/me")
def api_me():
    return jsonify({"user": redact_user(current_user())})


@app.post("/api/auth/profile")
def api_profile():
    user = current_user()
    if not user:
        return jsonify({"error": "Sign in required to update profile."}), 401
    if user["username"] == "patient1" and not is_admin(user):
        return jsonify({"error": "Demo account P1 is read-only for visitors. Only Admin can modify project/demo configuration."}), 403
    body = request.get_json() or {}
    if not is_admin(user):
        # Non-admin self-registered patients cannot modify admin-level bot credentials
        for restricted in ("telegram_bot_token", "callmebot_apikey"):
            body.pop(restricted, None)
    updated = db.update_user_profile(user["id"], body)
    return jsonify({"user": redact_user(updated)})


# -------------------- ADMIN-ONLY CONTROLS --------------------
@app.get("/api/admin/overview")
def api_admin_overview():
    if not is_admin():
        return jsonify({"error": "Admin authentication required."}), 403
    return jsonify(
        {
            "users": [redact_user(u) for u in db.list_users()],
            "records": db.list_records(None, limit=120),
            "alerts": db.list_alerts(None, limit=60),
            "reports": db.list_reports(None, limit=60),
            "settings": db.get_system_settings(),
        }
    )


@app.post("/api/admin/settings")
def api_admin_settings():
    if not is_admin():
        return jsonify({"error": "Only Admin can change project settings."}), 403
    body = request.get_json() or {}
    saved = db.update_system_settings(body)
    return jsonify({"settings": saved})


@app.delete("/api/admin/records/<int:record_id>")
def api_admin_delete_record(record_id: int):
    if not is_admin():
        return jsonify({"error": "Only Admin can delete database records."}), 403
    deleted = db.delete_record(record_id)
    return jsonify({"deleted": deleted, "id": record_id})


# -------------------- PATIENT RECORDS (WITH TIMING) --------------------
@app.get("/api/records")
def api_get_records():
    user = current_user()
    pcode = request.args.get("patient_code") or (user["patient_code"] if user else "P1")
    limit = min(200, int(request.args.get("limit", 80)))
    return jsonify({"patient_code": pcode, "records": db.list_records(pcode, limit=limit)})


@app.post("/api/records")
def api_add_record():
    user = current_user()
    body = request.get_json() or {}
    # Guests record into GUEST sandbox so P1's protected baseline is not overwritten by casual visitors
    if not user:
        pcode = "GUEST"
    elif is_admin(user):
        pcode = body.get("patient_code") or "P1"
    else:
        pcode = user["patient_code"]
    rec = db.insert_record(
        {
            "user_id": user["id"] if user else None,
            "patient_code": pcode,
            "recorded_at": body.get("recorded_at"),
            "bpm": body.get("bpm", 72),
            "spo2": body.get("spo2", 97),
            "body_temp": body.get("body_temp", 36.7),
            "room_temp": body.get("room_temp", 28.0),
            "humidity": body.get("humidity", 60.0),
            "hrv_rmssd": body.get("hrv_rmssd", 0.0),
            "rhythm_points": body.get("rhythm_points", 0),
            "risk_points": body.get("risk_points", 0),
            "risk_level": body.get("risk_level", "NORMAL"),
            "ml_class": body.get("ml_class", "N"),
            "ml_confidence": body.get("ml_confidence", 0.0),
            "ai_feedback": body.get("ai_feedback", ""),
            "source": body.get("source", "simulation"),
        }
    )
    return jsonify({"record": rec})


# -------------------- ML ENGINE (GITHUB MIT-BIH + PERSONAL TEST) --------------------
@app.get("/api/ml/info")
def api_ml_info():
    return jsonify({"metadata": get_model_metadata()})


@app.post("/api/ml/predict")
def api_ml_predict():
    body = request.get_json() or {}
    samples = body.get("ecg") or body.get("samples")
    fs = float(body.get("fs", 250.0))
    res = predict_ecg(
        samples=samples,
        fs=fs,
        bpm=body.get("bpm"),
        spo2=body.get("spo2"),
        body_temp=body.get("body_temp"),
        irregular=bool(body.get("irregular", False)),
    )
    return jsonify(res)


@app.post("/api/ml/test-personal")
def api_ml_test_personal():
    body = request.get_json() or {}
    mode = body.get("mode", "custom")
    if mode == "suite":
        return jsonify({"suite": run_personal_tests()})

    raw_samples = body.get("samples")
    if isinstance(raw_samples, str):
        parsed = []
        for tok in re.split(r"[\s,;]+", raw_samples.strip()):
            if not tok:
                continue
            try:
                parsed.append(float(tok))
            except ValueError:
                pass
        raw_samples = parsed

    bpm = float(body.get("bpm", 72))
    spo2 = float(body.get("spo2", 97))
    body_temp = float(body.get("body_temp", 36.7))
    irregular = bool(body.get("irregular", False))
    fs = float(body.get("fs", 250.0))

    res = predict_ecg(
        samples=raw_samples if raw_samples else None,
        fs=fs,
        bpm=bpm,
        spo2=spo2,
        body_temp=body_temp,
        irregular=irregular,
    )

    # Also build AI advice & nearest hospital if warning/critical
    nearest = find_nearest_hospitals(
        lat=body.get("lat"),
        lng=body.get("lng"),
        preset=body.get("preset", "kuratoli_aiub"),
        limit=3,
    )
    v = Vitals(
        level=res["overall_risk_level"],
        bpm=bpm,
        spo2=spo2,
        body_temp=body_temp,
        ml_class=res["predicted_class"],
        ml_confidence=res["confidence"],
        lang=body.get("lang", "en"),
    )
    fb = condition_feedback(v, nearest)

    if body.get("save_to_db", True):
        user = current_user()
        pcode = (user["patient_code"] if user else "GUEST")
        if is_admin(user):
            pcode = body.get("patient_code") or "P1"
        db.insert_record(
            {
                "user_id": user["id"] if user else None,
                "patient_code": pcode,
                "bpm": bpm,
                "spo2": spo2,
                "body_temp": body_temp,
                "hrv_rmssd": res["signal_features"]["rmssd_ms"],
                "risk_points": res["overall_risk_points"],
                "risk_level": res["overall_risk_level"],
                "ml_class": res["predicted_class"],
                "ml_confidence": res["confidence"],
                "ai_feedback": fb["text"],
                "source": "personal_test",
            }
        )

    return jsonify({"prediction": res, "feedback": fb, "nearest": nearest})


# -------------------- NEAREST HOSPITALS & ON-DUTY DOCTORS --------------------
@app.get("/api/hospitals/nearest")
def api_nearest_hospitals():
    lat = request.args.get("lat", type=float)
    lng = request.args.get("lng", type=float)
    preset = request.args.get("preset", default="kuratoli_aiub")
    limit = min(10, request.args.get("limit", default=5, type=int))
    return jsonify(find_nearest_hospitals(lat=lat, lng=lng, preset=preset, limit=limit))


# -------------------- CONDITION-AWARE AI ASSISTANT --------------------
@app.post("/advise")
@app.post("/api/ai/advise")
def advise():
    v = read_vitals()
    nearest = find_nearest_hospitals(lat=v.lat, lng=v.lng, preset=v.preset, limit=3)
    fb = condition_feedback(v, nearest)
    llm_text = llm("Give condition-aware feedback for: " + ctx(v))
    final_text = safe(llm_text or fb["text"], fb["text"], v.level)
    fb["advice"] = final_text
    return jsonify({"advice": final_text, **fb})


@app.post("/chat")
@app.post("/api/ai/chat")
def chat():
    v = read_vitals()
    nearest = find_nearest_hospitals(lat=v.lat, lng=v.lng, preset=v.preset, limit=3)
    fb = condition_feedback(v, nearest)
    q = v.question.lower()
    if any(k in q for k in ("doctor", "hospital", "nearest", "clinic", "emergency", "কে আছে", "হাসপাতাল", "ডাক্তার")):
        top = nearest["hospitals"][0]
        doc = top["on_duty_doctor"]
        ans = (
            f"Nearest hospital right now ({nearest['checked_at']}): {top['name']} ({top['distance_km']} km, ~{top['eta_minutes']} min). "
            f"On-duty doctor now ({nearest['shift_label']}): {doc['name']} ({doc['specialty']}), Phone: {doc['phone']}, ER: {top['emergency_phone']}."
        )
        return jsonify({"answer": safe(ans, ans, v.level), "nearest": nearest})

    t = llm(f"Patient question: {v.question}\nCurrent data: {ctx(v)}")
    return jsonify({"answer": safe(t or fb["text"], fb["text"], v.level), "feedback": fb})


# -------------------- REPORTS & PDF EXPORT --------------------
@app.post("/api/reports")
def api_create_report():
    user = current_user()
    body = request.get_json() or {}
    base_url = body.get("base_url") or request.host_url.rstrip("/")

    bpm = float(body.get("bpm", 72))
    spo2 = float(body.get("spo2", 97))
    body_temp = float(body.get("body_temp", 36.7))
    room_temp = float(body.get("room_temp", 28.0))
    humidity = float(body.get("humidity", 60.0))
    hrv_rmssd = float(body.get("hrv_rmssd", 0.0))
    risk_points = int(body.get("risk_points", 0))
    risk_level = str(body.get("risk_level", "NORMAL")).upper()

    # Run ML inference if samples given or synthesize from current vitals
    ml_res = predict_ecg(
        samples=body.get("ecg"),
        fs=float(body.get("fs", 250.0)),
        bpm=bpm,
        spo2=spo2,
        body_temp=body_temp,
        irregular=bool(body.get("irregular", False)),
    )

    nearest = find_nearest_hospitals(
        lat=body.get("lat"),
        lng=body.get("lng"),
        preset=body.get("preset", "kuratoli_aiub"),
        limit=2,
    )
    top_h = nearest["hospitals"][0]
    on_duty = top_h["on_duty_doctor"]

    v = Vitals(
        level=risk_level,
        bpm=bpm,
        spo2=spo2,
        body_temp=body_temp,
        room_temp=room_temp,
        humidity=humidity,
        ml_class=ml_res["predicted_class"],
        ml_confidence=ml_res["confidence"],
        lang=body.get("lang", "en"),
    )
    fb = condition_feedback(v, nearest)

    report = db.create_report(
        {
            "user_id": user["id"] if user else None,
            "patient_code": body.get("patient_code") or (user["patient_code"] if user else "P1"),
            "patient_name": body.get("patient_name") or (user["full_name"] if user else "Patient 1 (P1)"),
            "patient_phone": body.get("patient_phone") or (user["phone"] if user else "+8801711000001"),
            "relative_name": body.get("relative_name") or (user["relative_name"] if user else "Emergency Guardian"),
            "relative_phone": body.get("relative_phone") or (user["relative_phone"] if user else "+8801850026233"),
            "bpm": bpm,
            "spo2": spo2,
            "body_temp": body_temp,
            "room_temp": room_temp,
            "humidity": humidity,
            "hrv_rmssd": hrv_rmssd,
            "risk_points": risk_points,
            "risk_level": risk_level,
            "ml_class": ml_res["predicted_class"],
            "ml_class_name": ml_res["class_name"],
            "ml_confidence": ml_res["confidence"],
            "ai_feedback": body.get("ai_feedback") or fb["text"],
            "doctor_summary": f"{on_duty['name']} ({on_duty['specialty']}) · Shift: {on_duty['shift']} · Phone: {on_duty['phone']}",
            "hospital_summary": f"{top_h['name']} ({top_h['distance_km']} km away, ~{top_h['eta_minutes']} min) · ER: {top_h['emergency_phone']}",
            "base_url": base_url,
        }
    )
    return jsonify({"report": report, "ml": ml_res, "nearest": nearest})


@app.get("/api/reports")
def api_list_reports():
    user = current_user()
    pcode = request.args.get("patient_code") or (user["patient_code"] if user else "P1")
    return jsonify({"reports": db.list_reports(pcode)})


@app.get("/api/reports/<report_uid>/pdf")
def api_download_report_pdf(report_uid: str):
    report = db.get_report(report_uid)
    if not report:
        return jsonify({"error": "Report not found."}), 404
    pdf_bytes = build_report_pdf(report)
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="TangiCare_{report_uid}.pdf"'},
    )


# -------------------- CRITICAL SOS ALERTS (TELEGRAM / WHATSAPP / TWILIO) --------------------
def send_telegram_alert(bot_token: str, chat_id: str, msg: str) -> tuple[bool, str]:
    if not (bot_token and chat_id):
        return False, "Telegram bot token or chat ID not configured."
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json={"chat_id": chat_id, "text": msg},
            timeout=8,
        )
        data = r.json()
        if r.ok and data.get("ok"):
            return True, "Telegram message delivered."
        return False, data.get("description", f"HTTP {r.status_code}")
    except Exception as exc:
        return False, str(exc)


def send_callmebot_whatsapp(phone: str, apikey: str, msg: str) -> tuple[bool, str]:
    if not (phone and apikey):
        return False, "CallMeBot WhatsApp API key or phone not configured."
    clean_phone = re.sub(r"[^\d+]", "", phone)
    try:
        r = requests.get(
            "https://api.callmebot.com/whatsapp.php",
            params={"phone": clean_phone, "text": msg, "apikey": apikey},
            timeout=8,
        )
        if r.ok:
            return True, "WhatsApp alert dispatched via CallMeBot."
        return False, f"CallMeBot HTTP {r.status_code}"
    except Exception as exc:
        return False, str(exc)


@app.get("/api/alerts")
def api_list_alerts():
    user = current_user()
    pcode = request.args.get("patient_code") or (user["patient_code"] if user else "P1")
    return jsonify({"alerts": db.list_alerts(pcode)})


@app.post("/alert")
@app.post("/api/alerts")
def alert():
    user = current_user()
    v = read_vitals()
    pcode = user["patient_code"] if user else "P1"
    patient_name = v.name or (user["full_name"] if user else "Patient 1 (P1)")
    rel_phone = v.to or (user["relative_phone"] if user else "") or "+8801850026233"

    nearest = find_nearest_hospitals(lat=v.lat, lng=v.lng, preset=v.preset, limit=1)
    top_h = nearest["hospitals"][0]
    msg = (
        f"🚨 TANGICARE SOS ALERT ({v.reason}): {patient_name} ({pcode}) is in {v.level} condition and did not respond! "
        f"HR {v.bpm:.0f} bpm, SpO2 {v.spo2:.0f}%, Temp {v.body_temp:.1f}°C. "
        f"Nearest Hospital: {top_h['name']} ({top_h['distance_km']} km, On-duty: {top_h['on_duty_doctor']['name']}). "
        f"Please call immediately!"
    )

    channels: list[dict[str, Any]] = []
    any_sent = False

    sys_cfg = db.get_system_settings()
    # 1. Telegram Bot API (Easiest free instant alert)
    tg_token = (
        (v.telegram_bot_token if is_admin(user) else "")
        or (user["telegram_bot_token"] if user else "")
        or sys_cfg.get("telegram_bot_token", "")
        or os.getenv("TELEGRAM_BOT_TOKEN", "")
    )
    tg_chat = (
        (v.telegram_chat_id if is_admin(user) else "")
        or (user["telegram_chat_id"] if user else "")
        or sys_cfg.get("telegram_chat_id", "")
        or os.getenv("TELEGRAM_CHAT_ID", "")
    )
    tg_ok, tg_detail = send_telegram_alert(tg_token, tg_chat, msg)
    if tg_token and tg_chat:
        channels.append({"channel": "Telegram", "sent": tg_ok, "detail": tg_detail})
        if tg_ok:
            any_sent = True

    # 2. WhatsApp via CallMeBot (Free) or direct wa.me deep link
    cmb_key = (
        (v.callmebot_apikey if is_admin(user) else "")
        or (user["callmebot_apikey"] if user else "")
        or sys_cfg.get("callmebot_apikey", "")
        or os.getenv("CALLMEBOT_APIKEY", "")
    )
    wa_ok, wa_detail = send_callmebot_whatsapp(rel_phone, cmb_key, msg)
    if cmb_key:
        channels.append({"channel": "WhatsApp (CallMeBot)", "sent": wa_ok, "detail": wa_detail})
        if wa_ok:
            any_sent = True

    clean_wa_num = re.sub(r"\D", "", rel_phone)
    wa_link = f"https://wa.me/{clean_wa_num}?text={urllib.parse.quote(msg)}" if clean_wa_num else ""

    # 3. Twilio SMS + Voice Call + Twilio WhatsApp (if configured)
    sid, tok, frm = os.getenv("TWILIO_SID"), os.getenv("TWILIO_TOKEN"), os.getenv("TWILIO_FROM")
    if sid and tok and frm and rel_phone:
        try:
            from twilio.rest import Client

            c = Client(sid, tok)
            c.messages.create(to=rel_phone, from_=frm, body=msg)
            c.calls.create(to=rel_phone, from_=frm, twiml=f"<Response><Say>{msg}</Say></Response>")
            channels.append({"channel": "Twilio SMS & Voice Call", "sent": True, "detail": f"Dispatched to {rel_phone}"})
            any_sent = True
        except Exception as exc:
            channels.append({"channel": "Twilio SMS & Voice Call", "sent": False, "detail": str(exc)})
    else:
        channels.append(
            {
                "channel": "Twilio SMS & Call",
                "sent": False,
                "detail": "Not configured (optional; configure Telegram Bot or CallMeBot WhatsApp or Twilio env vars).",
            }
        )

    status = "DISPATCHED" if any_sent else "LOGGED_READY"
    summary_detail = "; ".join(f"{c['channel']}: {c['detail']}" for c in channels)
    db.insert_alert(
        {
            "user_id": user["id"] if user else None,
            "patient_code": pcode,
            "channel": ", ".join(c["channel"] for c in channels if c["sent"]) or "Dashboard + WhatsApp Link",
            "recipient": rel_phone,
            "message": msg,
            "status": status,
            "response_detail": summary_detail,
            "bpm": v.bpm,
            "spo2": v.spo2,
            "body_temp": v.body_temp,
            "risk_level": v.level,
        }
    )

    return jsonify(
        {
            "sent": any_sent,
            "status": status,
            "message": msg,
            "recipient": rel_phone,
            "whatsapp_link": wa_link,
            "channels": channels,
            "error": None if any_sent else "No automated Telegram/WhatsApp/Twilio key set yet; alert logged to DB & WhatsApp link ready.",
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
