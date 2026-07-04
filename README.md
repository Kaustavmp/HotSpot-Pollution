# Neighbourhood Pollution Hotspot Map

A working prototype that fuses **citizen photos + ground sensors + satellite data**
into a live hotspot map, forecasts the next 24 hours, and lets a municipal
user dispatch a water-mist cannon or cleanup crew to a specific grid cell.

## What's real vs. simulated (be upfront about this to judges)
| Component | Status |
|---|---|
| Grid-based hotspot fusion formula | **Real**, runs live |
| Photo upload + decay-weighted scoring | **Real**, runs live |
| 24h forecast (wind-drift + diurnal model) | **Real**, runs live (simple, explainable — not a black box) |
| Photo severity classification | **Real** if you set `ANTHROPIC_API_KEY` (uses Claude vision) — otherwise falls back to a manual severity slider |
| AI-generated situation reports (`/api/brief`) | **Real** if `ANTHROPIC_API_KEY` is set (Claude turns the fused numbers into a plain-language alert + recommended action) — otherwise falls back to a rule-based summary so the demo never breaks |
| Ground sensors (CPCB/OpenAQ style) | **Simulated** — swap in a real API call in `sensor_reading()` |
| Satellite aerosol data | **Simulated** — swap in Sentinel-5P / Google Earth Engine in `satellite_value()` |
| Dispatch to real crews (SMS/Slack) | **Simulated** — logged in-memory, easy to wire to Twilio |

This split is intentional: the *fusion, scoring, and forecasting logic* — the
actual hard/interesting part — is real and running. The raw data feeds are
stubbed so you can demo immediately and swap in live APIs post-hackathon.

## Run it

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** — the frontend is served automatically from
the same server (no separate build step needed).

### Optional: enable real AI photo classification
```bash
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn main:app --reload --port 8000
```
When a photo is uploaded with a key set, the backend sends it to Claude's
vision API and asks for a 0–5 smoke/dust/fire severity rating, and uses that
instead of the manual slider.

## How the hotspot score works
For every ~650m grid cell:
```
score = 0.35 * nearest_sensor_reading
      + 0.35 * satellite_aerosol_value
      + 0.30 * decayed_photo_reports
```
Photo reports decay with both distance (`exp(-distance/0.4km)`) and age
(`exp(-age_hours/3)`), so a report from an hour ago nearby matters far more
than one from 5 hours ago across town. This is a transparent formula, not a
trained model — deliberately, so it's auditable by a municipal officer.

## How the 24h prediction works
Rather than a heavy ML pipeline, we project the satellite "blobs" downwind
using a fixed wind vector (`WIND_DIRECTION_DEG`, `WIND_SPEED_KMH`) hour by
hour, blend with a diurnal traffic curve (rush-hour bumps at 8am/6pm), and
decay the photo-report signal over time. Each cell reports its predicted peak
score and the hour it's expected to hit. This is intentionally simple and
explainable — swap in Facebook Prophet or an LSTM once you have real
historical data to train on.

## How it works now (weather-app style)
Tap **anywhere** on the map and you instantly get a report for that spot —
current score, sensor/satellite/photo breakdown, and an AI-generated
situation report — no form to fill, no button to press first. Adding a
photo is a separate, optional action for sharpening future reports at that
location; it's never required to see a report.

## Demo script (2 minutes)
1. Open the map — a few hotspots are already glowing, including one **far
   from any blue sensor dot** (the "hidden industrial cluster") — this is the
   whole pitch: sensors alone miss it, fusion catches it.
2. Tap that hotspot → the sidebar instantly shows its score breakdown *and*
   a Claude-generated situation report with a recommended action — like
   checking the weather at that spot.
3. Tap a clear-looking area nearby and optionally add a photo report there →
   tap it again to see the score update in real time.
4. Toggle "Show 24h Prediction" → point out a downwind cell projected to spike
   in a few hours, driven by the wind vector.
5. Tap a hotspot → Dispatch a water-mist cannon → show the dispatch log.

Make sure `ANTHROPIC_API_KEY` is set before your demo so the report badge
shows "✦ Claude AI" and not the rule-based fallback.

## Next steps to make this production-real
- Replace `FAKE_SENSORS` with a live OpenAQ/CPCB API poll.
- Replace `SATELLITE_BLOBS` with Sentinel-5P NO2/aerosol index via Google
  Earth Engine, queried per grid cell.
- Persist photos/dispatches to Postgres/PostGIS instead of in-memory lists.
- Add real SMS/Slack dispatch via Twilio.
- Train an actual time-series model (Prophet/LSTM) once enough historical
  fused data has been collected.
