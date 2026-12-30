"""UrbanPulse AI local API smoke tests.
Run from the project root while FastAPI is running:
    py test_urbanpulse_api.py
"""
import json
from datetime import datetime
from pathlib import Path
import requests

BASE = "http://127.0.0.1:8000"
REPORT = Path("api_test_report.txt")
lines = []

def record(status, name, detail=""):
    line = f"[{status}] {name}" + (f" — {detail}" if detail else "")
    print(line)
    lines.append(line)

print("URBANPULSE AI - AUTOMATED API TEST")
try:
    r = requests.get(BASE + "/openapi.json", timeout=15)
    r.raise_for_status()
    spec = r.json()
    record("PASS", "OpenAPI document", f"HTTP {r.status_code}")
except Exception as e:
    record("FAIL", "API connection", str(e))
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    raise SystemExit("Start FastAPI first, then run this script.")

# Test all documented GET routes without required path/query parameters.
for route, methods in spec.get("paths", {}).items():
    op = methods.get("get")
    if not op:
        continue
    if "{" in route:
        record("SKIP", "GET " + route, "requires a path parameter")
        continue
    required = [p.get("name", "parameter") for p in op.get("parameters", [])
                if p.get("in") == "query" and p.get("required")]
    if required:
        record("SKIP", "GET " + route, "requires query: " + ", ".join(required))
        continue
    try:
        res = requests.get(BASE + route, timeout=15)
        record("PASS" if res.status_code < 400 else "FAIL",
               "GET " + route, f"HTTP {res.status_code}")
    except Exception as e:
        record("FAIL", "GET " + route, str(e))

# Read road IDs from the locations endpoint.
road_ids = []
try:
    res = requests.get(BASE + "/traffic/locations", timeout=15)
    res.raise_for_status()
    data = res.json()

    def collect(obj):
        if isinstance(obj, dict):
            for key in ("location_id", "id"):
                val = obj.get(key)
                if isinstance(val, str) and val:
                    road_ids.append(val)
                    break
            for val in obj.values():
                if isinstance(val, (dict, list)):
                    collect(val)
        elif isinstance(obj, list):
            for val in obj:
                collect(val)

    collect(data)
    road_ids = list(dict.fromkeys(road_ids))
    record("PASS", "GET /traffic/locations", f"{len(road_ids)} IDs found")
except Exception as e:
    record("FAIL", "GET /traffic/locations", str(e))

# Prediction is read-only; no account or database records are created.
if road_ids:
    for road_id in road_ids:
        payload = {
            "location_id": road_id,
            "prediction_time": datetime.now().replace(second=0, microsecond=0).isoformat(),
            "temperature_c": 25.0,
            "rain_1h_mm": 0.0,
            "weather": "Clear"
        }
        try:
            res = requests.post(BASE + "/traffic/predict", json=payload, timeout=20)
            detail = f"HTTP {res.status_code}"
            try:
                detail += " — " + json.dumps(res.json())[:180]
            except ValueError:
                detail += " — " + res.text[:180]
            record("PASS" if res.status_code < 400 else "FAIL",
                   f"POST /traffic/predict ({road_id})", detail)
        except Exception as e:
            record("FAIL", f"POST /traffic/predict ({road_id})", str(e))
else:
    record("SKIP", "Prediction tests", "no road IDs could be read from the locations response")

passed = sum(x.startswith("[PASS]") for x in lines)
failed = sum(x.startswith("[FAIL]") for x in lines)
skipped = sum(x.startswith("[SKIP]") for x in lines)
summary = f"SUMMARY: {passed} passed | {failed} failed | {skipped} skipped"
print("\n" + summary)
lines += ["", summary, "This is an API smoke test, not a security audit or model-accuracy test."]
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"Report saved to: {REPORT.resolve()}")
