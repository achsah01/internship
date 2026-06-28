

"""
step1_build_grid_mask.py 
════════════════════════════════════════════════════════════════════════════
Build 0.045° grid (INSAT-3DS native ~5 km) and rasterise fire_points.csv
onto it, producing fire_mask.npy and timestamps.npy.

KEY DESIGN:
  • Grid exactly matches INSAT-3DS L2P fire product pixel spacing
  • IST timestamps used as primary grouping key
  • Vectorised nearest-neighbour rasterisation (fast for 4 months)
  • Metadata saved: ist_hours.npy (float), season_flags.npy (0/1)

════════════════════════════════════════════════════════════════════════════
"""

import os, logging
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(BASE_DIR, "outputs", "logs"), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(BASE_DIR, "outputs", "logs", "step1.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

CSV_PATH = os.path.join(BASE_DIR, "outputs", "fire_points.csv")
OUT_DIR  = os.path.join(BASE_DIR, "outputs")

LAT_MIN, LAT_MAX = 27.0, 33.0
LON_MIN, LON_MAX = 73.8, 78.0
RESOLUTION       = 0.045   # degrees — INSAT-3DS native fire product spacing


def main():
    assert os.path.exists(CSV_PATH), f"Run step0 first. Missing: {CSV_PATH}"

    df = pd.read_csv(CSV_PATH)
    log.info(f"Loaded {len(df):,} fire points")

    # ── Build grid ────────────────────────────────────────────────────────────
    lats = np.arange(LAT_MIN, LAT_MAX + RESOLUTION / 2, RESOLUTION)
    lons = np.arange(LON_MIN, LON_MAX + RESOLUTION / 2, RESOLUTION)
    lats = lats[lats <= LAT_MAX + 1e-9]
    lons = lons[lons <= LON_MAX + 1e-9]

    n_lat, n_lon = len(lats), len(lons)
    log.info(f"Grid: {n_lat} lat × {n_lon} lon  ({RESOLUTION}° ≈ {RESOLUTION*111:.1f} km)")
    log.info(f"  Lat: {lats[0]:.4f}–{lats[-1]:.4f}")
    log.info(f"  Lon: {lons[0]:.4f}–{lons[-1]:.4f}")
    log.info(f"  Total cells: {n_lat*n_lon:,}")

    # ── Build timestamp index ─────────────────────────────────────────────────
    # Group by IST minute (truncate to minute precision)
    df["ist_min"] = df["datetime_ist"].str[:16]   # "2025-11-01T15:30"

    # Representative unix_ts and ist_hour per IST minute group
    grp = df.groupby("ist_min").agg(
        unix_ts  = ("unix_ts",  "first"),
        ist_hour = ("ist_hour", "first"),
        season   = ("season",   "first"),
    ).reset_index().sort_values("unix_ts")

    unique_ist  = grp["ist_min"].values
    ts_utc_unix = grp["unix_ts"].values.astype(np.int64)
    ist_hours   = grp["ist_hour"].values.astype(np.float32)
    season_flag = (grp["season"] == "OCT_NOV").values.astype(np.uint8)

    n_t = len(unique_ist)
    log.info(f"Unique timestamps: {n_t}")
    log.info(f"  APR_MAY: {(season_flag == 0).sum()}  OCT_NOV: {(season_flag == 1).sum()}")

    # ── Rasterise fire points → fire_mask ─────────────────────────────────────
    fire_mask = np.zeros((n_t, n_lat, n_lon), dtype=np.uint8)
    ist_to_idx = {s: i for i, s in enumerate(unique_ist)}

    lat_arr = df["lat"].values
    lon_arr = df["lon"].values
    ist_arr = df["ist_min"].values

    # Vectorised nearest-neighbour: argmin distance to grid axis
    lat_idx = np.argmin(np.abs(lat_arr[:, None] - lats[None, :]), axis=1)
    lon_idx = np.argmin(np.abs(lon_arr[:, None] - lons[None, :]), axis=1)

    for k in range(len(df)):
        t = ist_to_idx.get(ist_arr[k])
        if t is None:
            continue
        i, j = lat_idx[k], lon_idx[k]
        if 0 <= i < n_lat and 0 <= j < n_lon:
            fire_mask[t, i, j] = 1

    total_px   = int(fire_mask.sum())
    fire_pct   = 100.0 * total_px / (n_t * n_lat * n_lon)
    fire_frames = int((fire_mask.sum(axis=(1,2)) > 0).sum())
    log.info(f"Fire mask: shape={fire_mask.shape}")
    log.info(f"  Total fire pixels : {total_px:,}  ({fire_pct:.3f}%)")
    log.info(f"  Frames with fire  : {fire_frames}/{n_t}")
    log.info(f"  Mean fires/frame  : {fire_mask.sum(axis=(1,2)).mean():.1f}")

    if total_px == 0:
        log.error("Zero fire pixels! Check lat/lon bounding box vs grid.")
        return

    # ── Per-season stats ──────────────────────────────────────────────────────
    for flag, name in [(0,"APR_MAY"),(1,"OCT_NOV")]:
        idx = np.where(season_flag == flag)[0]
        if len(idx):
            px = int(fire_mask[idx].sum())
            log.info(f"  {name}: {len(idx)} frames, {px:,} fire pixels")

    # ── First 10 frames ───────────────────────────────────────────────────────
    counts = fire_mask.sum(axis=(1,2))
    log.info("\nFirst 10 frames:")
    for i in range(min(10, n_t)):
        log.info(f"  [{i:3d}] {unique_ist[i]}  fires={counts[i]}")

    # ── Save ─────────────────────────────────────────────────────────────────
    np.savez(os.path.join(OUT_DIR, "grid.npz"),
             lats=lats, lons=lons,
             n_lat=np.int32(n_lat), n_lon=np.int32(n_lon),
             lat_min=LAT_MIN, lat_max=LAT_MAX,
             lon_min=LON_MIN, lon_max=LON_MAX,
             resolution=np.float32(RESOLUTION))

    np.save(os.path.join(OUT_DIR, "fire_mask.npy"),        fire_mask)
    np.save(os.path.join(OUT_DIR, "timestamps.npy"),       ts_utc_unix)
    np.save(os.path.join(OUT_DIR, "timestamps_ist.npy"),   unique_ist)
    np.save(os.path.join(OUT_DIR, "ist_hours.npy"),        ist_hours)
    np.save(os.path.join(OUT_DIR, "season_flags.npy"),     season_flag)

    log.info("\nSaved: grid.npz, fire_mask.npy, timestamps.npy, "
             "timestamps_ist.npy, ist_hours.npy, season_flags.npy")
    log.info("Step 1 complete ✓")


if __name__ == "__main__":
    main()

