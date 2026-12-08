"""SQLite persistence layer for TangiCare-IoT (users, timestamped records, alerts, reports)."""
from __future__ import annotations

import os
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

from werkzeug.security import check_password_hash, generate_password_hash

DB_PATH = (
    "/tmp/tangicare.db"
    if os.getenv("VERCEL")
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "tangicare.db")
)


def now_local_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            patient_code TEXT NOT NULL,
            phone TEXT NOT NULL DEFAULT '',
            relative_name TEXT NOT NULL DEFAULT '',
            relative_phone TEXT NOT NULL DEFAULT '',
            telegram_bot_token TEXT NOT NULL DEFAULT '',
            telegram_chat_id TEXT NOT NULL DEFAULT '',
            callmebot_apikey TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL DEFAULT 'patient',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS patient_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            patient_code TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            bpm REAL NOT NULL,
            spo2 REAL NOT NULL,
            body_temp REAL NOT NULL,
            room_temp REAL NOT NULL DEFAULT 28.0,
            humidity REAL NOT NULL DEFAULT 60.0,
            hrv_rmssd REAL NOT NULL DEFAULT 0.0,
            rhythm_points INTEGER NOT NULL DEFAULT 0,
            risk_points INTEGER NOT NULL DEFAULT 0,
            risk_level TEXT NOT NULL,
            ml_class TEXT NOT NULL DEFAULT 'N',
            ml_confidence REAL NOT NULL DEFAULT 0.0,
            ai_feedback TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT 'simulation',
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            patient_code TEXT NOT NULL,
            triggered_at TEXT NOT NULL,
            channel TEXT NOT NULL,
            recipient TEXT NOT NULL,
            message TEXT NOT NULL,
            status TEXT NOT NULL,
            response_detail TEXT NOT NULL DEFAULT '',
            bpm REAL NOT NULL DEFAULT 0,
            spo2 REAL NOT NULL DEFAULT 0,
            body_temp REAL NOT NULL DEFAULT 0,
            risk_level TEXT NOT NULL DEFAULT 'CRITICAL'
        );

        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_uid TEXT UNIQUE NOT NULL,
            user_id INTEGER,
            patient_code TEXT NOT NULL,
            patient_name TEXT NOT NULL,
            patient_phone TEXT NOT NULL,
            relative_name TEXT NOT NULL DEFAULT '',
            relative_phone TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            bpm REAL NOT NULL,
            spo2 REAL NOT NULL,
            body_temp REAL NOT NULL,
            room_temp REAL NOT NULL DEFAULT 28.0,
            humidity REAL NOT NULL DEFAULT 60.0,
            hrv_rmssd REAL NOT NULL DEFAULT 0.0,
            risk_points INTEGER NOT NULL DEFAULT 0,
            risk_level TEXT NOT NULL,
            ml_class TEXT NOT NULL DEFAULT 'N',
            ml_class_name TEXT NOT NULL DEFAULT 'Normal Sinus / Non-Ectopic Beat',
            ml_confidence REAL NOT NULL DEFAULT 0.0,
            ai_feedback TEXT NOT NULL,
            doctor_summary TEXT NOT NULL DEFAULT '',
            hospital_summary TEXT NOT NULL DEFAULT '',
            dashboard_url TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS system_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.commit()

    # Ensure admin account exists (password configurable via TANGICARE_ADMIN_PASSWORD env var)
    admin_pw = os.getenv("TANGICARE_ADMIN_PASSWORD") or secrets.token_urlsafe(32)
    admin_row = cur.execute("SELECT id FROM users WHERE username = 'admin'").fetchone()
    if admin_row is None:
        cur.execute(
            """
            INSERT INTO users (
                username, password_hash, full_name, patient_code, phone,
                relative_name, relative_phone, role, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "admin",
                generate_password_hash(admin_pw),
                "Md. Tawfiqul Islam Tamal (Admin)",
                "ADMIN",
                "+8801711000001",
                "Emergency Guardian",
                "+8801850026233",
                "admin",
                now_local_iso(),
            ),
        )
        conn.commit()
    elif os.getenv("TANGICARE_ADMIN_PASSWORD"):
        cur.execute(
            "UPDATE users SET password_hash = ? WHERE username = 'admin'",
            (generate_password_hash(admin_pw),),
        )
        conn.commit()

    # Seed default demo patient P1 if no patient exists
    existing = cur.execute("SELECT COUNT(*) FROM users WHERE role != 'admin'").fetchone()[0]
    if existing == 0:
        cur.execute(
            """
            INSERT INTO users (
                username, password_hash, full_name, patient_code, phone,
                relative_name, relative_phone, role, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "patient1",
                generate_password_hash("tangicare123"),
                "Patient 1 (P1)",
                "P1",
                "+8801711000001",
                "Emergency Guardian",
                "+8801850026233",
                "patient",
                now_local_iso(),
            ),
        )
        p1_id = cur.lastrowid
        base_time = datetime.now().astimezone()
        seed_rows = [
            (72, 98, 36.7, 27.8, 58, 42.0, 0, 0, "NORMAL", "N", 94.2, "Readings are normal and stable.", "baseline"),
            (76, 97, 36.8, 28.1, 60, 38.5, 0, 0, "NORMAL", "N", 92.8, "Healthy sinus rhythm observed.", "baseline"),
            (108, 94, 37.9, 29.0, 64, 24.0, 1, 3, "CAUTION", "S", 81.4, "Mild elevation detected. Try 4-7-8 breathing meditation and drink water.", "baseline"),
        ]
        for idx, (bpm, spo2, bt, rt, rh, hrv, rpts, pts, lv, mlc, mlconf, fb, src) in enumerate(seed_rows):
            ts = (base_time - timedelta(minutes=(len(seed_rows) - idx) * 15)).isoformat(timespec="seconds")
            cur.execute(
                """
                INSERT INTO patient_records (
                    user_id, patient_code, recorded_at, bpm, spo2, body_temp,
                    room_temp, humidity, hrv_rmssd, rhythm_points, risk_points,
                    risk_level, ml_class, ml_confidence, ai_feedback, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (p1_id, "P1", ts, bpm, spo2, bt, rt, rh, hrv, rpts, pts, lv, mlc, mlconf, fb, src),
            )
        conn.commit()
    conn.close()


def serialize_user(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    d.pop("password_hash", None)
    return d


def create_user(
    username: str,
    password: str,
    full_name: str,
    phone: str = "",
    relative_name: str = "",
    relative_phone: str = "",
    telegram_bot_token: str = "",
    telegram_chat_id: str = "",
    callmebot_apikey: str = "",
) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    count = cur.execute("SELECT COUNT(*) FROM users WHERE role != 'admin'").fetchone()[0]
    patient_code = f"P{count + 1}"
    cur.execute(
        """
        INSERT INTO users (
            username, password_hash, full_name, patient_code, phone,
            relative_name, relative_phone, telegram_bot_token,
            telegram_chat_id, callmebot_apikey, role, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'patient', ?)
        """,
        (
            username.strip().lower(),
            generate_password_hash(password),
            full_name.strip(),
            patient_code,
            phone.strip(),
            relative_name.strip(),
            relative_phone.strip(),
            telegram_bot_token.strip(),
            telegram_chat_id.strip(),
            callmebot_apikey.strip(),
            now_local_iso(),
        ),
    )
    conn.commit()
    row = cur.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    conn.close()
    return serialize_user(row)


def authenticate_user(username: str, password: str) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
    conn.close()
    if row and check_password_hash(row["password_hash"], password):
        return serialize_user(row)
    return None


def get_user_by_id(user_id: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return serialize_user(row)


def update_user_profile(user_id: int, fields: dict) -> dict | None:
    allowed = {
        "full_name",
        "phone",
        "relative_name",
        "relative_phone",
        "telegram_bot_token",
        "telegram_chat_id",
        "callmebot_apikey",
    }
    updates = {k: str(v).strip() for k, v in fields.items() if k in allowed and v is not None}
    if not updates:
        return get_user_by_id(user_id)
    cols = ", ".join(f"{k} = ?" for k in updates)
    vals = list(updates.values()) + [user_id]
    conn = get_conn()
    conn.execute(f"UPDATE users SET {cols} WHERE id = ?", vals)
    conn.commit()
    conn.close()
    return get_user_by_id(user_id)


def insert_record(data: dict) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    ts = data.get("recorded_at") or now_local_iso()
    cur.execute(
        """
        INSERT INTO patient_records (
            user_id, patient_code, recorded_at, bpm, spo2, body_temp,
            room_temp, humidity, hrv_rmssd, rhythm_points, risk_points,
            risk_level, ml_class, ml_confidence, ai_feedback, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data.get("user_id"),
            data.get("patient_code", "P1"),
            ts,
            float(data.get("bpm", 72)),
            float(data.get("spo2", 97)),
            float(data.get("body_temp", 36.7)),
            float(data.get("room_temp", 28.0)),
            float(data.get("humidity", 60.0)),
            float(data.get("hrv_rmssd", 0.0)),
            int(data.get("rhythm_points", 0)),
            int(data.get("risk_points", 0)),
            str(data.get("risk_level", "NORMAL")),
            str(data.get("ml_class", "N")),
            float(data.get("ml_confidence", 0.0)),
            str(data.get("ai_feedback", "")),
            str(data.get("source", "simulation")),
        ),
    )
    conn.commit()
    row = cur.execute("SELECT * FROM patient_records WHERE id = ?", (cur.lastrowid,)).fetchone()
    conn.close()
    return dict(row)


def list_records(patient_code: str | None = None, limit: int = 100) -> list[dict]:
    conn = get_conn()
    if patient_code:
        rows = conn.execute(
            "SELECT * FROM patient_records WHERE patient_code = ? ORDER BY id DESC LIMIT ?",
            (patient_code, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM patient_records ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def insert_alert(data: dict) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    ts = data.get("triggered_at") or now_local_iso()
    cur.execute(
        """
        INSERT INTO alerts (
            user_id, patient_code, triggered_at, channel, recipient,
            message, status, response_detail, bpm, spo2, body_temp, risk_level
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            data.get("user_id"),
            data.get("patient_code", "P1"),
            ts,
            str(data.get("channel", "system")),
            str(data.get("recipient", "")),
            str(data.get("message", "")),
            str(data.get("status", "logged")),
            str(data.get("response_detail", "")),
            float(data.get("bpm", 0)),
            float(data.get("spo2", 0)),
            float(data.get("body_temp", 0)),
            str(data.get("risk_level", "CRITICAL")),
        ),
    )
    conn.commit()
    row = cur.execute("SELECT * FROM alerts WHERE id = ?", (cur.lastrowid,)).fetchone()
    conn.close()
    return dict(row)


def list_alerts(patient_code: str | None = None, limit: int = 50) -> list[dict]:
    conn = get_conn()
    if patient_code:
        rows = conn.execute(
            "SELECT * FROM alerts WHERE patient_code = ? ORDER BY id DESC LIMIT ?",
            (patient_code, limit),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_report(data: dict) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    uid = f"RPT-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    ts = now_local_iso()
    base_url = str(data.get("base_url") or "http://localhost:8000").rstrip("/")
    pcode = str(data.get("patient_code") or "P1")
    dash_url = f"{base_url}/?view=dashboard&patient={pcode}&report={uid}"
    cur.execute(
        """
        INSERT INTO reports (
            report_uid, user_id, patient_code, patient_name, patient_phone,
            relative_name, relative_phone, created_at, bpm, spo2, body_temp,
            room_temp, humidity, hrv_rmssd, risk_points, risk_level,
            ml_class, ml_class_name, ml_confidence, ai_feedback,
            doctor_summary, hospital_summary, dashboard_url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            uid,
            data.get("user_id"),
            pcode,
            str(data.get("patient_name", "Patient 1")),
            str(data.get("patient_phone", "+8801711000001")),
            str(data.get("relative_name", "Emergency Guardian")),
            str(data.get("relative_phone", "+8801850026233")),
            ts,
            float(data.get("bpm", 72)),
            float(data.get("spo2", 97)),
            float(data.get("body_temp", 36.7)),
            float(data.get("room_temp", 28.0)),
            float(data.get("humidity", 60.0)),
            float(data.get("hrv_rmssd", 0.0)),
            int(data.get("risk_points", 0)),
            str(data.get("risk_level", "NORMAL")),
            str(data.get("ml_class", "N")),
            str(data.get("ml_class_name", "Normal Sinus / Non-Ectopic Beat")),
            float(data.get("ml_confidence", 0.0)),
            str(data.get("ai_feedback", "")),
            str(data.get("doctor_summary", "")),
            str(data.get("hospital_summary", "")),
            dash_url,
        ),
    )
    conn.commit()
    row = cur.execute("SELECT * FROM reports WHERE id = ?", (cur.lastrowid,)).fetchone()
    conn.close()
    return dict(row)


def get_report(report_uid: str) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM reports WHERE report_uid = ?", (report_uid,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_reports(patient_code: str | None = None, limit: int = 30) -> list[dict]:
    conn = get_conn()
    if patient_code:
        rows = conn.execute(
            "SELECT * FROM reports WHERE patient_code = ? ORDER BY id DESC LIMIT ?",
            (patient_code, limit),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM reports ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_users() -> list[dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
    conn.close()
    return [serialize_user(r) for r in rows]


def delete_record(record_id: int) -> bool:
    conn = get_conn()
    cur = conn.execute("DELETE FROM patient_records WHERE id = ?", (record_id,))
    conn.commit()
    changed = cur.rowcount > 0
    conn.close()
    return changed


def get_system_settings() -> dict:
    conn = get_conn()
    rows = conn.execute("SELECT key, value FROM system_settings").fetchall()
    conn.close()
    return {r["key"]: r["value"] for r in rows}


def update_system_settings(fields: dict) -> dict:
    allowed = {
        "project_title",
        "demo_readonly",
        "default_relative_phone",
        "telegram_bot_token",
        "telegram_chat_id",
        "callmebot_apikey",
    }
    conn = get_conn()
    for k, v in fields.items():
        if k in allowed and v is not None:
            conn.execute(
                "INSERT INTO system_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (k, str(v).strip()),
            )
    conn.commit()
    conn.close()
    return get_system_settings()
