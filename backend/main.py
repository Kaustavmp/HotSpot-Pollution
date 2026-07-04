"""
Neighbourhood Pollution Hotspot Map — Backend
------------------------------------------------
Fuses citizen photos + simulated ground sensors + simulated satellite
aerosol data into a grid-based hotspot score, forecasts the next 24h,
and lets municipal users log a dispatch action.

Run:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Optional: export ANTHROPIC_API_KEY=sk-ant-...  to enable:
  - real photo classification via Claude vision (falls back to a manual
    severity slider without a key)
  - real AI-generated situation reports via /api/brief (falls back to a
    rule-based summary without a key, so the demo never breaks)
"""

import base64
import math
import os
import random
import time
import uuid
from typing import List, Optional

import requests
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Pollution Hotspot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Config: bounding box for the demo neighbourhood (default: Bhubaneswar area)
# ---------------------------------------------------------------------------
BBOX = {"lat_min": 20.22, "lat_max": 20.32, "lon_min": 85.78, "lon_max": 85.88}
CELL_SIZE = 0.006  # ~650m squares -> "neighbourhood" resolution

# Simulated wind (drives the 24h prediction). Direction = degrees, where the
# wind is blowing TOWARDS (0=N, 90=E, 180=S, 270=W).
WIND_DIRECTION_DEG = 60.0
WIND_SPEED_KMH = 8.0

# Simulated fixed ground sensors (like CPCB/OpenAQ stations) — sparse,
# which is exactly the gap this project fills.
FAKE_SENSORS = [
    {"id": "S1", "name": "City Center Station", "lat": 20.271, "lon": 85.841, "base_aqi": 140},
    {"id": "S2", "name": "Ring Road Station", "lat": 20.297, "lon": 85.800, "base_aqi": 110},
    {"id": "S3", "name": "River Front Station", "lat": 20.245, "lon": 85.860, "base_aqi": 90},
]

# Simulated satellite aerosol "blobs" — background pollution sources.
# One of these (industrial cluster) sits FAR from any ground sensor,
# which is the "hidden hotspot" the pitch is about.
SATELLITE_BLOBS = [
    {"name": "Traffic Junction", "lat": 20.271, "lon": 85.841, "sigma": 0.010, "intensity": 90},
    {"name": "Hidden Industrial Cluster", "lat": 20.305, "lon": 85.865, "sigma": 0.012, "intensity": 130},
    {"name": "Garbage Dump Zone", "lat": 20.235, "lon": 85.805, "sigma": 0.008, "intensity": 100},
]

# In-memory stores (swap for a real DB in production)
PHOTOS: List[dict] = []
DISPATCH_LOG: List[dict] = []

# ---------------------------------------------------------------------------
# Grid generation
# ---------------------------------------------------------------------------
def build_grid():
    cells = []
    lat = BBOX["lat_min"]
    row = 0
    while lat < BBOX["lat_max"]:
        col = 0
        lon = BBOX["lon_min"]
        while lon < BBOX["lon_max"]:
            cells.append({
                "id": f"{row}-{col}",
                "lat": round(lat + CELL_SIZE / 2, 5),
                "lon": round(lon + CELL_SIZE / 2, 5),
                "bounds": [[lat, lon], [lat + CELL_SIZE, lon + CELL_SIZE]],
            })
            lon += CELL_SIZE
            col += 1
        lat += CELL_SIZE
        row += 1
    return cells


GRID = build_grid()


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Simulated data sources
# ---------------------------------------------------------------------------
def diurnal_factor(t: float) -> float:
    """Rush-hour bump twice a day, smooth otherwise."""
    hour = time.localtime(t).tm_hour + time.localtime(t).tm_min / 60
    morning = math.exp(-((hour - 8.5) ** 2) / 3)
    evening = math.exp(-((hour - 18.5) ** 2) / 3)
    return 0.75 + 0.5 * (morning + evening)


def sensor_reading(sensor: dict, t: float) -> float:
    seed = int(t // 300)  # changes every 5 minutes
    rng = random.Random(f"{sensor['id']}-{seed}")
    noise = rng.uniform(-8, 8)
    return max(20, sensor["base_aqi"] * diurnal_factor(t) + noise)


def nearest_sensor_value(lat: float, lon: float, t: float) -> float:
    """Inverse-distance-weighted AQI from all ground sensors."""
    weights, values = [], []
    for s in FAKE_SENSORS:
        d = max(haversine_km(lat, lon, s["lat"], s["lon"]), 0.05)
        w = 1 / (d ** 2)
        weights.append(w)
        values.append(sensor_reading(s, t) * w)
    return sum(values) / sum(weights)


def satellite_value(lat: float, lon: float, t: float, shift_km: float = 0.0, shift_bearing: float = None) -> float:
    """Sum of gaussian aerosol blobs, optionally shifted (for forecasting wind drift)."""
    bearing = shift_bearing if shift_bearing is not None else WIND_DIRECTION_DEG
    dlat = (shift_km / 111.0) * math.cos(math.radians(bearing))
    dlon = (shift_km / (111.0 * math.cos(math.radians(lat)))) * math.sin(math.radians(bearing))
    total = 0.0
    for b in SATELLITE_BLOBS:
        blat, blon = b["lat"] + dlat, b["lon"] + dlon
        d = haversine_km(lat, lon, blat, blon)
        total += b["intensity"] * math.exp(-(d ** 2) / (2 * (b["sigma"] * 111) ** 2))
    return total * (0.85 + 0.3 * diurnal_factor(t))


def photo_score(lat: float, lon: float, t: float) -> float:
    """Decayed contribution of nearby recent citizen photo reports."""
    score = 0.0
    for p in PHOTOS:
        age_hr = (t - p["timestamp"]) / 3600
        if age_hr > 6:
            continue
        d = haversine_km(lat, lon, p["lat"], p["lon"])
        spatial_decay = math.exp(-d / 0.4)
        time_decay = math.exp(-age_hr / 3)
        score += p["severity"] * 20 * spatial_decay * time_decay
    return score


# ---------------------------------------------------------------------------
# Hotspot scoring
# ---------------------------------------------------------------------------
W_SENSOR, W_SATELLITE, W_PHOTO = 0.35, 0.35, 0.30


def cell_score(cell: dict, t: float) -> dict:
    sensor_val = nearest_sensor_value(cell["lat"], cell["lon"], t)
    sat_val = satellite_value(cell["lat"], cell["lon"], t)
    photo_val = photo_score(cell["lat"], cell["lon"], t)

    # normalize each roughly to 0-100 before blending
    sensor_n = min(sensor_val / 3.0, 100)
    sat_n = min(sat_val, 100)
    photo_n = min(photo_val, 100)

    blended = W_SENSOR * sensor_n + W_SATELLITE * sat_n + W_PHOTO * photo_n
    return {
        "cell_id": cell["id"],
        "lat": cell["lat"],
        "lon": cell["lon"],
        "bounds": cell["bounds"],
        "score": round(blended, 1),
        "breakdown": {
            "sensor": round(sensor_n, 1),
            "satellite": round(sat_n, 1),
            "photo": round(photo_n, 1),
        },
    }


def severity_label(score: float) -> str:
    if score >= 70:
        return "severe"
    if score >= 45:
        return "moderate"
    if score >= 20:
        return "mild"
    return "clear"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/grid")
def get_grid():
    return {"bbox": BBOX, "cell_size": CELL_SIZE, "cells": GRID}


def nearest_cell(lat: float, lon: float) -> dict:
    return min(GRID, key=lambda c: haversine_km(lat, lon, c["lat"], c["lon"]))


@app.get("/api/cell")
def get_cell(lat: float, lon: float):
    """Instant report for any tapped point — finds the nearest grid cell and
    returns its live score, like tapping a location in a weather app."""
    t = time.time()
    cell = nearest_cell(lat, lon)
    scored = cell_score(cell, t)
    scored["label"] = severity_label(scored["score"])
    return scored


@app.get("/api/hotspots")
def get_hotspots():
    t = time.time()
    results = [cell_score(c, t) for c in GRID]
    for r in results:
        r["label"] = severity_label(r["score"])
    results.sort(key=lambda r: -r["score"])
    return {
        "timestamp": t,
        "wind": {"direction_deg": WIND_DIRECTION_DEG, "speed_kmh": WIND_SPEED_KMH},
        "sensors": FAKE_SENSORS,
        "hotspots": results,
    }


@app.get("/api/predict")
def predict_24h():
    """Very lightweight forecast: shift satellite blobs downwind hour by hour
    and blend with a diurnal traffic curve. Deliberately simple & explainable
    rather than a black box, for municipal trust."""
    now = time.time()
    forecasts = []
    for c in GRID:
        hourly = []
        for h in range(1, 25):
            t = now + h * 3600
            shift_km = (WIND_SPEED_KMH * h) * 0.15  # damped drift distance
            sat_val = satellite_value(c["lat"], c["lon"], t, shift_km=shift_km)
            sensor_val = nearest_sensor_value(c["lat"], c["lon"], t)
            photo_val = photo_score(c["lat"], c["lon"], t) * math.exp(-h / 8)  # photo signal fades
            sensor_n, sat_n, photo_n = min(sensor_val / 3.0, 100), min(sat_val, 100), min(photo_val, 100)
            blended = W_SENSOR * sensor_n + W_SATELLITE * sat_n + W_PHOTO * photo_n
            hourly.append(round(blended, 1))
        peak = max(hourly)
        peak_hour = hourly.index(peak) + 1
        if peak >= 45:
            forecasts.append({
                "cell_id": c["id"],
                "lat": c["lat"],
                "lon": c["lon"],
                "bounds": c["bounds"],
                "hourly": hourly,
                "peak_score": peak,
                "peak_in_hours": peak_hour,
                "label": severity_label(peak),
            })
    forecasts.sort(key=lambda f: -f["peak_score"])
    return {
        "generated_at": now,
        "wind": {"direction_deg": WIND_DIRECTION_DEG, "speed_kmh": WIND_SPEED_KMH},
        "forecasts": forecasts,
    }


def rule_based_brief(cell: dict, breakdown: dict, wind: dict, nearby_notes: List[str]) -> str:
    """Fallback if no ANTHROPIC_API_KEY is set — still useful, just not LLM-generated."""
    dominant = max(breakdown, key=breakdown.get)
    dominant_label = {"sensor": "ground sensor readings", "satellite": "satellite aerosol data", "photo": "citizen photo reports"}[dominant]
    lines = [
        f"Hotspot at cell {cell['cell_id']} (score {cell['score']}/100), driven mainly by {dominant_label}.",
        f"Wind is moving {wind['speed_kmh']} km/h toward {int(wind['direction_deg'])}°, so pollution here is likely drifting further in that direction.",
    ]
    if nearby_notes:
        lines.append(f"Recent citizen reports nearby mention: {'; '.join(nearby_notes[:2])}.")
    if cell["score"] >= 70:
        lines.append("Recommended action: dispatch a cleanup crew and water-mist cannon immediately.")
    elif cell["score"] >= 45:
        lines.append("Recommended action: send a crew to inspect within the next few hours.")
    else:
        lines.append("Recommended action: continue monitoring, no immediate dispatch needed.")
    return " ".join(lines)


async def generate_ai_brief(cell: dict, breakdown: dict, wind: dict, nearby_notes: List[str]) -> dict:
    """Ask Claude to turn raw fused numbers into a plain-language alert +
    recommendation for a municipal officer. Falls back to a rule-based
    summary if no API key is configured, so the demo never breaks."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return {"text": rule_based_brief(cell, breakdown, wind, nearby_notes), "generated_by": "rule-based (no API key set)"}

    notes_str = "; ".join(nearby_notes) if nearby_notes else "none"
    prompt = (
        "You are an assistant for a municipal pollution-control officer. "
        "Given the fused sensor data below for one neighbourhood grid cell, write a SHORT "
        "situation report (max 3 sentences): what's likely happening, why (cite which data "
        "source dominates), which direction it's likely to spread given the wind, and one "
        "concrete recommended action (e.g. dispatch water-mist cannon / cleanup crew / just monitor). "
        "Be concrete and actionable, not generic.\n\n"
        f"Overall hotspot score: {cell['score']}/100\n"
        f"Sensor-derived AQI signal (0-100 scale): {breakdown['sensor']}\n"
        f"Satellite aerosol signal (0-100 scale): {breakdown['satellite']}\n"
        f"Citizen photo report signal (0-100 scale): {breakdown['photo']}\n"
        f"Recent citizen report notes: {notes_str}\n"
        f"Wind: {wind['speed_kmh']} km/h toward {wind['direction_deg']}°\n"
    )
    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-sonnet-5",
                "max_tokens": 200,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=15,
        )
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
        if not text:
            raise ValueError("empty response")
        return {"text": text, "generated_by": "claude-sonnet-5"}
    except Exception:
        return {"text": rule_based_brief(cell, breakdown, wind, nearby_notes), "generated_by": "rule-based (AI call failed)"}


@app.get("/api/brief")
async def brief(cell_id: str):
    t = time.time()
    target = next((c for c in GRID if c["id"] == cell_id), None)
    if target is None:
        return {"error": "unknown cell_id"}
    scored = cell_score(target, t)
    scored["label"] = severity_label(scored["score"])
    nearby_notes = []
    for p in PHOTOS:
        if p.get("note") and haversine_km(target["lat"], target["lon"], p["lat"], p["lon"]) < 0.6:
            nearby_notes.append(p["note"])
    wind = {"direction_deg": WIND_DIRECTION_DEG, "speed_kmh": WIND_SPEED_KMH}
    result = await generate_ai_brief(scored, scored["breakdown"], wind, nearby_notes)
    return {"cell": scored, "brief": result["text"], "generated_by": result["generated_by"]}


class PhotoOut(BaseModel):
    id: str
    lat: float
    lon: float
    severity: int
    note: Optional[str]
    timestamp: float
    classified_by: str


async def classify_with_claude(image_bytes: bytes) -> Optional[int]:
    """Optional real classification via Claude vision. Returns severity 1-5."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        b64 = base64.b64encode(image_bytes).decode()
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": "claude-sonnet-5",
                "max_tokens": 20,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                        {"type": "text", "text": (
                            "Does this photo show smoke, dust, fire, or visible air pollution? "
                            "Reply with ONLY a single integer 0-5 (0 = none, 5 = severe)."
                        )},
                    ],
                }],
            },
            timeout=15,
        )
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        digits = "".join(ch for ch in text if ch.isdigit())
        return max(0, min(5, int(digits[:1]))) if digits else None
    except Exception:
        return None


@app.post("/api/photos", response_model=PhotoOut)
async def upload_photo(
    lat: float = Form(...),
    lon: float = Form(...),
    severity: int = Form(3),
    note: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    classified_by = "manual"
    final_severity = severity
    if file is not None:
        contents = await file.read()
        ai_severity = await classify_with_claude(contents)
        if ai_severity is not None:
            final_severity = ai_severity
            classified_by = "claude-vision"

    record = {
        "id": str(uuid.uuid4())[:8],
        "lat": lat,
        "lon": lon,
        "severity": final_severity,
        "note": note,
        "timestamp": time.time(),
        "classified_by": classified_by,
    }
    PHOTOS.append(record)
    return record


@app.get("/api/photos")
def list_photos():
    return sorted(PHOTOS, key=lambda p: -p["timestamp"])[:100]


class DispatchIn(BaseModel):
    cell_id: str
    lat: float
    lon: float
    resource_type: str  # "water_mist_cannon" | "cleanup_crew"
    note: Optional[str] = None


@app.post("/api/dispatch")
def dispatch(payload: DispatchIn):
    entry = {
        "id": str(uuid.uuid4())[:8],
        "cell_id": payload.cell_id,
        "lat": payload.lat,
        "lon": payload.lon,
        "resource_type": payload.resource_type,
        "note": payload.note,
        "timestamp": time.time(),
        "status": "dispatched",
    }
    DISPATCH_LOG.append(entry)
    return {"message": f"{payload.resource_type.replace('_', ' ').title()} dispatched to cell {payload.cell_id}", "entry": entry}


@app.get("/api/dispatch")
def list_dispatch():
    return sorted(DISPATCH_LOG, key=lambda d: -d["timestamp"])


@app.get("/api/health")
def health():
    return {"status": "ok", "cells": len(GRID), "photos": len(PHOTOS), "dispatches": len(DISPATCH_LOG)}


# Serve the frontend (index.html + assets) at the root
frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
