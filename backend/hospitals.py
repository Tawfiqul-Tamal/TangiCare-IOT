"""Nearest hospitals & shift-aware on-duty doctor recommendation for TangiCare-IoT."""
from __future__ import annotations

import math
from datetime import datetime

AREA_PRESETS = {
    "kuratoli_aiub": {"label": "Kuratoli / AIUB Campus, Dhaka", "lat": 23.8221, "lng": 90.4274},
    "bashundhara": {"label": "Bashundhara R/A, Dhaka", "lat": 23.8135, "lng": 90.4326},
    "banani": {"label": "Banani / Kemal Ataturk, Dhaka", "lat": 23.7937, "lng": 90.4066},
    "gulshan": {"label": "Gulshan-2, Dhaka", "lat": 23.7925, "lng": 90.4150},
    "uttara": {"label": "Uttara Sector 7, Dhaka", "lat": 23.8686, "lng": 90.4005},
    "dhanmondi": {"label": "Dhanmondi 27, Dhaka", "lat": 23.7510, "lng": 90.3765},
    "mirpur": {"label": "Mirpur 10, Dhaka", "lat": 23.8069, "lng": 90.3687},
    "shahbagh": {"label": "Shahbagh / Ramna, Dhaka", "lat": 23.7389, "lng": 90.3958},
}

HOSPITALS = [
    {
        "id": "evercare",
        "name": "Evercare Hospital Dhaka",
        "address": "Plot 81, Block E, Bashundhara R/A, Dhaka 1229",
        "lat": 23.8103,
        "lng": 90.4312,
        "emergency_phone": "+8809666710678",
        "hotline": "10678",
        "er_24_7": True,
        "cardiac_icu": True,
        "doctors": {
            "morning": {"name": "Dr. Shamsul Haque", "specialty": "Senior Cardiologist", "phone": "+8801711-880101", "shift": "08:00 - 15:59"},
            "evening": {"name": "Dr. Nusrat Jahan", "specialty": "Interventional Cardiologist", "phone": "+8801711-880102", "shift": "16:00 - 23:59"},
            "night": {"name": "Dr. Farhan Ahmed", "specialty": "Emergency Cardiac Officer (ER)", "phone": "+8801711-880103", "shift": "00:00 - 07:59"},
        },
    },
    {
        "id": "kurmitola",
        "name": "Kurmitola General Hospital",
        "address": "Tongi Diversion Rd, Dhaka Cantonment, Dhaka 1206",
        "lat": 23.8186,
        "lng": 90.4095,
        "emergency_phone": "+8802-55062388",
        "hotline": "02-55062388",
        "er_24_7": True,
        "cardiac_icu": True,
        "doctors": {
            "morning": {"name": "Dr. Kamrul Hasan", "specialty": "Cardiology & Internal Medicine", "phone": "+8801712-440201", "shift": "08:00 - 15:59"},
            "evening": {"name": "Dr. Tasnim Chowdhury", "specialty": "Emergency & Telemetry Physician", "phone": "+8801712-440202", "shift": "16:00 - 23:59"},
            "night": {"name": "Dr. Mahmudul Karim", "specialty": "Night Duty ER Physician", "phone": "+8801712-440203", "shift": "00:00 - 07:59"},
        },
    },
    {
        "id": "united",
        "name": "United Hospital Limited",
        "address": "Plot 15, Road 71, Gulshan-2, Dhaka 1212",
        "lat": 23.8047,
        "lng": 90.4156,
        "emergency_phone": "+8809666710666",
        "hotline": "10666",
        "er_24_7": True,
        "cardiac_icu": True,
        "doctors": {
            "morning": {"name": "Prof. Dr. Momenuzzaman", "specialty": "Chief Cardiologist", "phone": "+8801819-330301", "shift": "08:00 - 15:59"},
            "evening": {"name": "Dr. Ayesha Siddiqua", "specialty": "Clinical Cardiologist", "phone": "+8801819-330302", "shift": "16:00 - 23:59"},
            "night": {"name": "Dr. Tariqul Islam", "specialty": "CCU & Emergency Registrar", "phone": "+8801819-330303", "shift": "00:00 - 07:59"},
        },
    },
    {
        "id": "ibnsina_badda",
        "name": "Ibn Sina Diagnostic & Consultation Center (Badda)",
        "address": "Cha-72/1, Progoti Sarani, North Badda, Dhaka 1212",
        "lat": 23.7849,
        "lng": 90.4257,
        "emergency_phone": "+8809610010615",
        "hotline": "10615",
        "er_24_7": True,
        "cardiac_icu": False,
        "doctors": {
            "morning": {"name": "Dr. Rafiqul Islam", "specialty": "Cardiology Specialist", "phone": "+8801715-550401", "shift": "08:00 - 15:59"},
            "evening": {"name": "Dr. Sabrina Rahman", "specialty": "Medicine & ECG Consultant", "phone": "+8801715-550402", "shift": "16:00 - 23:59"},
            "night": {"name": "Dr. Ashraful Alam", "specialty": "On-Call Emergency Doctor", "phone": "+8801715-550403", "shift": "00:00 - 07:59"},
        },
    },
    {
        "id": "square",
        "name": "Square Hospitals Ltd.",
        "address": "18/F Bir Uttam Qazi Nuruzzaman Sarak, Panthapath, Dhaka 1205",
        "lat": 23.7529,
        "lng": 90.3816,
        "emergency_phone": "+8802-8144400",
        "hotline": "10616",
        "er_24_7": True,
        "cardiac_icu": True,
        "doctors": {
            "morning": {"name": "Dr. Touhiduzzaman", "specialty": "Consultant Cardiologist", "phone": "+8801713-770501", "shift": "08:00 - 15:59"},
            "evening": {"name": "Dr. Farzana Yasmin", "specialty": "Arrhythmia & Echo Specialist", "phone": "+8801713-770502", "shift": "16:00 - 23:59"},
            "night": {"name": "Dr. Nafis Chowdhury", "specialty": "Emergency Cardiac Resident", "phone": "+8801713-770503", "shift": "00:00 - 07:59"},
        },
    },
    {
        "id": "nicvd",
        "name": "National Institute of Cardiovascular Diseases (NICVD)",
        "address": "Sher-e-Bangla Nagar, Dhaka 1207",
        "lat": 23.7713,
        "lng": 90.3712,
        "emergency_phone": "+8802-48114842",
        "hotline": "999",
        "er_24_7": True,
        "cardiac_icu": True,
        "doctors": {
            "morning": {"name": "Dr. Abdullah Al Shafi", "specialty": "Senior Cardiac Surgeon", "phone": "+8801716-220601", "shift": "08:00 - 15:59"},
            "evening": {"name": "Dr. Mahbuba Khatun", "specialty": "CCU Cardiologist", "phone": "+8801716-220602", "shift": "16:00 - 23:59"},
            "night": {"name": "Dr. Imran Hossain", "specialty": "24/7 Cardiac Emergency Officer", "phone": "+8801716-220603", "shift": "00:00 - 07:59"},
        },
    },
    {
        "id": "uttara_crescent",
        "name": "Uttara Crescent Hospital",
        "address": "House 21, Road 15, Rabindra Sarani, Sector 3, Uttara, Dhaka",
        "lat": 23.8648,
        "lng": 90.3982,
        "emergency_phone": "+8801713-489999",
        "hotline": "01713-489999",
        "er_24_7": True,
        "cardiac_icu": True,
        "doctors": {
            "morning": {"name": "Dr. Rezwanul Kabir", "specialty": "Cardiology & Chest Specialist", "phone": "+8801714-660701", "shift": "08:00 - 15:59"},
            "evening": {"name": "Dr. Sadia Afrin", "specialty": "Internal Medicine & Telemetry", "phone": "+8801714-660702", "shift": "16:00 - 23:59"},
            "night": {"name": "Dr. Mehedi Hasan", "specialty": "Emergency Medical Officer", "phone": "+8801714-660703", "shift": "00:00 - 07:59"},
        },
    },
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def current_shift(hour: int | None = None) -> tuple[str, str]:
    h = datetime.now().hour if hour is None else hour % 24
    if 8 <= h < 16:
        return "morning", "Morning Shift (08:00 - 16:00)"
    if 16 <= h < 24:
        return "evening", "Evening Shift (16:00 - 00:00)"
    return "night", "Night Emergency Shift (00:00 - 08:00)"


def find_nearest_hospitals(
    lat: float | None = None,
    lng: float | None = None,
    preset: str = "kuratoli_aiub",
    limit: int = 5,
    hour: int | None = None,
) -> dict:
    if lat is None or lng is None:
        p = AREA_PRESETS.get(preset, AREA_PRESETS["kuratoli_aiub"])
        lat, lng = p["lat"], p["lng"]
        location_label = p["label"]
    else:
        location_label = f"GPS ({lat:.4f}, {lng:.4f})"

    shift_key, shift_label = current_shift(hour)
    now_str = datetime.now().astimezone().strftime("%I:%M %p, %d %b %Y")

    ranked = []
    for hosp in HOSPITALS:
        dist = haversine_km(lat, lng, hosp["lat"], hosp["lng"])
        eta_min = max(4, int(round((dist / 22.0) * 60 + 3)))
        on_duty = hosp["doctors"][shift_key]
        maps_url = f"https://www.google.com/maps/dir/?api=1&destination={hosp['lat']},{hosp['lng']}"
        ranked.append(
            {
                "id": hosp["id"],
                "name": hosp["name"],
                "address": hosp["address"],
                "lat": hosp["lat"],
                "lng": hosp["lng"],
                "distance_km": round(dist, 2),
                "eta_minutes": eta_min,
                "emergency_phone": hosp["emergency_phone"],
                "hotline": hosp["hotline"],
                "er_24_7": hosp["er_24_7"],
                "cardiac_icu": hosp["cardiac_icu"],
                "maps_url": maps_url,
                "on_duty_doctor": {
                    **on_duty,
                    "shift_key": shift_key,
                    "status": "On Duty Now",
                },
                "all_shifts": hosp["doctors"],
            }
        )

    ranked.sort(key=lambda x: x["distance_km"])
    return {
        "checked_at": now_str,
        "shift_key": shift_key,
        "shift_label": shift_label,
        "location_label": location_label,
        "user_lat": lat,
        "user_lng": lng,
        "hospitals": ranked[:limit],
        "presets": AREA_PRESETS,
    }
