


"""
step0_kml_to_csv.py  
════════════════════════════════════════════════════════════════════════════
Parse all INSAT-3DS L2P fire KML files for 4 months (Apr, May, Oct, Nov 2025)
→ outputs/fire_points.csv

IMPROVEMENTS:
  • IST stored as PRIMARY timestamp (UTC secondary) — diurnal learning correct
  • NO FIRE DETECTED placemarks explicitly skipped by <name> check
  • Full lat/lon precision (no rounding) — 0.045° grid needs it
  • ist_hour stored as float for direct diurnal encoding downstream
  • Recursive glob across all sub-folders (apr/, may/, oct/, nov/)
  • Season column added (APR_MAY or OCT_NOV) for seasonal feature engineering

BOUNDING BOX: lat 27–33, lon 73.8–78  (Punjab-Haryana core)

OUTPUT COLUMNS:
  datetime_ist  — "2025-11-01T15:30:00+05:30"  (PRIMARY)
  datetime_utc  — "2025-11-01T10:00:00Z"
  unix_ts       — int64 UTC seconds
  ist_hour      — float (e.g. 15.5 = 15:30 IST)
  season        — "OCT_NOV" or "APR_MAY"
  lat, lon      — full KML precision
  filename

════════════════════════════════════════════════════════════════════════════
"""

import os, re, csv, glob, logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSAT_ROOT = os.path.join(BASE_DIR, "data", "insat", "2025")
OUT_CSV    = os.path.join(BASE_DIR, "outputs", "fire_points.csv")

os.makedirs(os.path.join(BASE_DIR, "outputs", "logs"), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(BASE_DIR, "outputs", "logs", "step0.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
LAT_MIN, LAT_MAX = 27.0, 33.0
LON_MIN, LON_MAX = 73.8, 78.0

IST = timezone(timedelta(hours=5, minutes=30))
UTC = timezone.utc

MONTH_MAP = {
    "JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,
    "JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12
}

# Season mapping by month number
def get_season(month: int) -> str:
    return "APR_MAY" if month in (4, 5) else "OCT_NOV"


# ── Date parsing ──────────────────────────────────────────────────────────────
def parse_dt(filename: str):
    """Extract UTC datetime from INSAT filename: 3SIMG_01NOV2025_0730_L2P_FIR_V01R00.kml"""
    m = re.search(r"(\d{2})([A-Z]{3})(\d{4})_(\d{2})(\d{2})", filename)
    if not m:
        return None
    day, mon, yr, hr, mi = m.groups()
    month = MONTH_MAP.get(mon)
    if not month:
        return None
    try:
        return datetime(int(yr), month, int(day), int(hr), int(mi), tzinfo=UTC)
    except ValueError:
        return None


# ── KML parsing ───────────────────────────────────────────────────────────────
def parse_kml(filepath: str, dt_utc: datetime) -> list:
    """
    Extract fire coordinates within bounding box from one KML file.
    Explicitly skips NO FIRE DETECTED placemarks.
    Keeps full float precision for 0.045° grid compatibility.
    """
    records = []
    try:
        root = ET.parse(filepath).getroot()
    except ET.ParseError as e:
        log.warning(f"XML error {os.path.basename(filepath)}: {e}")
        return records

    for placemark in root.iter():
        tag = placemark.tag.split("}")[-1] if "}" in placemark.tag else placemark.tag
        if tag != "Placemark":
            continue

        # Skip NO FIRE DETECTED
        no_fire = False
        for child in placemark.iter():
            ctag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if ctag == "name" and child.text and "NO FIRE" in child.text.upper():
                no_fire = True
                break
        if no_fire:
            continue

        # Extract coordinates
        for child in placemark.iter():
            ctag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if ctag != "coordinates":
                continue
            text = (child.text or "").strip()
            for token in text.split():
                parts = token.split(",")
                if len(parts) < 2:
                    continue
                try:
                    lon, lat = float(parts[0]), float(parts[1])
                except ValueError:
                    continue
                if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
                    continue

                dt_ist   = dt_utc.astimezone(IST)
                ist_hour = dt_ist.hour + dt_ist.minute / 60.0

                records.append({
                    "datetime_ist": dt_ist.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
                    "datetime_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "unix_ts":      int(dt_utc.timestamp()),
                    "ist_hour":     round(ist_hour, 4),
                    "season":       get_season(dt_utc.month),
                    "lat":          lat,   # full precision
                    "lon":          lon,
                    "filename":     os.path.basename(filepath),
                })
    return records


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    kml_files = sorted(glob.glob(
        os.path.join(INSAT_ROOT, "**", "*.kml"), recursive=True
    ))
    log.info(f"INSAT root   : {INSAT_ROOT}")
    log.info(f"KML files    : {len(kml_files):,}")
    log.info(f"Bbox         : lat [{LAT_MIN},{LAT_MAX}]  lon [{LON_MIN},{LON_MAX}]")

    if not kml_files:
        log.error("No KML files found! Check INSAT_ROOT path.")
        return

    all_records, no_fire_count, parse_fail = [], 0, 0

    for fp in kml_files:
        dt = parse_dt(os.path.basename(fp))
        if dt is None:
            parse_fail += 1
            continue
        recs = parse_kml(fp, dt)
        if not recs:
            no_fire_count += 1
        else:
            log.info(f"  {os.path.basename(fp)} → {len(recs)} pts")
        all_records.extend(recs)

    log.info("─" * 55)
    log.info(f"Total KML         : {len(kml_files):,}")
    log.info(f"No fire/bbox      : {no_fire_count:,}")
    log.info(f"Parse errors      : {parse_fail:,}")
    log.info(f"Fire points total : {len(all_records):,}")

    if not all_records:
        log.error("Zero records — check INSAT path and bbox")
        return

    # Sort by UTC
    all_records.sort(key=lambda r: r["unix_ts"])

    # Season summary
    seasons = {}
    for r in all_records:
        seasons[r["season"]] = seasons.get(r["season"], 0) + 1
    for s, n in sorted(seasons.items()):
        log.info(f"  Season {s}: {n:,} points")

    fieldnames = ["datetime_ist","datetime_utc","unix_ts","ist_hour",
                  "season","lat","lon","filename"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_records)

    log.info(f"CSV saved → {OUT_CSV}")
    log.info("Step 0 complete ✓")


if __name__ == "__main__":
    main()


