


"""
step2_era5_processing.py
════════════════════════════════════════════════════════════════════════════
Load ERA5 NetCDF for 4 months (Apr, May, Oct, Nov 2025) from region
lat 25-35N, lon 71-80E  (2° padding beyond fire bbox to eliminate NaN).

ERA5 VARIABLES (9 total):
  Instant : u10, v10, t2m, d2m, sp, skt, ssrd, swvl1
  Accum   : tp

DERIVED (computed here):
  wind_mag    = sqrt(u10²+v10²)
  wind_dir    = arctan2(v10,u10) in degrees [0,360]
  rh          = relative humidity (%) from t2m, d2m
  vpd         = vapour pressure deficit (kPa)
  hour_sin    = sin(2π×IST_hour/24)  — diurnal fire encoding
  hour_cos    = cos(2π×IST_hour/24)

NaN FIX:
  • ERA5 downloaded over lat 25-35, lon 71-80 → covers fire bbox with margin
  • fill_value=None in RegularGridInterpolator → extrapolation not NaN
  • Nearest-neighbour spatial fill for any residual NaN
  • Channel-mean fill as last resort

════════════════════════════════════════════════════════════════════════════
"""

import os, glob, logging
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import uniform_filter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(BASE_DIR, "outputs", "logs"), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(BASE_DIR, "outputs", "logs", "step2.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

ERA5_ROOT = os.path.join(BASE_DIR, "data", "era5")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")

INSTANT_VARS = ["u10", "v10", "t2m", "d2m", "sp", "skt", "ssrd", "swvl1"]
ACCUM_VARS   = ["tp"]


# ── ERA5 loading ──────────────────────────────────────────────────────────────
def decode_time(ds):
    if "valid_time" not in ds.coords:
        if "time" in ds.coords:
            ds = ds.rename({"time": "valid_time"})
    vt = ds["valid_time"]
    if np.issubdtype(vt.dtype, np.integer) or np.issubdtype(vt.dtype, np.floating):
        ds = ds.assign_coords(valid_time=pd.to_datetime(vt.values, unit="s", utc=True))
    return ds

def flip_lat(ds):
    lname = "latitude" if "latitude" in ds.dims else "lat"
    if ds[lname].values[0] > ds[lname].values[-1]:
        ds = ds.isel({lname: slice(None, None, -1)})
    return ds

def load_month(folder):
    inst = sorted(glob.glob(os.path.join(folder, "*instant*.nc")))
    accm = sorted(glob.glob(os.path.join(folder, "*accum*.nc")))
    if not inst or not accm:
        log.warning(f"  Missing nc files in {os.path.basename(folder)}")
        return None
    ds_i = flip_lat(decode_time(xr.open_dataset(inst[0])))
    ds_a = flip_lat(decode_time(xr.open_dataset(accm[0])))
    keep_i = [v for v in INSTANT_VARS if v in ds_i.data_vars]
    keep_a = [v for v in ACCUM_VARS   if v in ds_a.data_vars]
    miss_i = [v for v in INSTANT_VARS if v not in ds_i.data_vars]
    if miss_i:
        log.warning(f"  {os.path.basename(folder)} missing instant vars: {miss_i}")
    ds = xr.merge([ds_i[keep_i], ds_a[keep_a]], join="inner")
    log.info(f"  {os.path.basename(folder)}: dims={dict(ds.dims)} vars={list(ds.data_vars)}")
    return ds


# ── Spatial interpolation — NaN-free ──────────────────────────────────────────
def interp_field(field, src_lats, src_lons, tgt_lats, tgt_lons):
    """
    Bilinear interpolation with fill_value=None (extrapolate instead of NaN).
    Handles any residual NaN by nearest-neighbour fill.
    """
    fn = RegularGridInterpolator(
        (src_lats, src_lons), field,
        method="linear", bounds_error=False,
        fill_value=None,   # extrapolate — no NaN at borders
    )
    lo2d, la2d = np.meshgrid(tgt_lons, tgt_lats)
    pts = np.column_stack([la2d.ravel(), lo2d.ravel()])
    out = fn(pts).reshape(len(tgt_lats), len(tgt_lons))
    return nn_fill(out)

def nn_fill(arr2d):
    """Nearest-neighbour fill any NaN in 2D field."""
    if not np.isnan(arr2d).any():
        return arr2d
    result = arr2d.copy()
    for r in [1, 3, 7, 15, 31]:
        if not np.isnan(result).any():
            break
        nan_mask = np.isnan(result)
        count = uniform_filter((~nan_mask).astype(float), size=2*r+1)
        total = uniform_filter(np.where(nan_mask, 0.0, result), size=2*r+1)
        filled = np.where(count > 0, total / np.maximum(count, 1e-9), np.nan)
        result = np.where(nan_mask, filled, result)
    return np.where(np.isnan(result), 0.0, result)


# ── Derived variables ─────────────────────────────────────────────────────────
def rh(t2m_k, d2m_k):
    t  = t2m_k - 273.15; td = d2m_k - 273.15
    es  = 6.112 * np.exp(17.67 * t  / (t  + 243.5))
    esd = 6.112 * np.exp(17.67 * td / (td + 243.5))
    return np.clip(100.0 * esd / es, 0.0, 100.0)

def vpd(t2m_k, rh_pct):
    t  = t2m_k - 273.15
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return np.clip(es * (1.0 - rh_pct / 100.0), 0.0, None)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Load grid and timestamps
    g        = np.load(os.path.join(OUT_DIR, "grid.npz"))
    tgt_lats = g["lats"].astype(float)
    tgt_lons = g["lons"].astype(float)
    n_lat, n_lon = int(g["n_lat"]), int(g["n_lon"])

    ts_unix  = np.load(os.path.join(OUT_DIR, "timestamps.npy"))
    ts_ist   = np.load(os.path.join(OUT_DIR, "timestamps_ist.npy"), allow_pickle=True)
    ist_hrs  = np.load(os.path.join(OUT_DIR, "ist_hours.npy"))
    n_t      = len(ts_unix)

    log.info(f"Fire grid  : {n_lat}×{n_lon}  res={float(g['resolution']):.3f}°")
    log.info(f"Timestamps : {n_t}")

    # Load ERA5 for all 4 months
    folders = sorted(glob.glob(os.path.join(ERA5_ROOT, "*-era5-*")))
    if not folders:
        log.error(f"No ERA5 folders found under {ERA5_ROOT}")
        log.error("Expected: apr-era5-2025, may-era5-2025, oct-era5-2025, nov-era5-2025")
        return
    log.info(f"ERA5 folders: {[os.path.basename(f) for f in folders]}")

    ds_list = [ds for f in folders if (ds := load_month(f)) is not None]
    if not ds_list:
        log.error("All ERA5 folders failed to load!")
        return

    ds = xr.concat(ds_list, dim="valid_time").sortby("valid_time")
    log.info(f"Combined ERA5: {ds.dims['valid_time']} timesteps  vars={list(ds.data_vars)}")

    # Check coverage
    lname  = "latitude"  if "latitude"  in ds.dims else "lat"
    loname = "longitude" if "longitude" in ds.dims else "lon"
    src_lats = ds[lname].values.astype(float)
    src_lons = ds[loname].values.astype(float)

    if src_lats[0] > tgt_lats[0] or src_lats[-1] < tgt_lats[-1]:
        log.warning(f"ERA5 lat [{src_lats[0]:.1f},{src_lats[-1]:.1f}] doesn't "
                    f"fully cover target [{tgt_lats[0]:.1f},{tgt_lats[-1]:.1f}] — "
                    "download with lat 25-35 to avoid extrapolation")
    if src_lons[0] > tgt_lons[0] or src_lons[-1] < tgt_lons[-1]:
        log.warning(f"ERA5 lon [{src_lons[0]:.1f},{src_lons[-1]:.1f}] doesn't "
                    f"fully cover target [{tgt_lons[0]:.1f},{tgt_lons[-1]:.1f}] — "
                    "download with lon 71-80")

    era5_unix = np.array(
        [int(pd.Timestamp(t).timestamp()) for t in ds["valid_time"].values],
        dtype=np.int64,
    )

    base_vars = [v for v in (INSTANT_VARS + ACCUM_VARS) if v in ds.data_vars]
    log.info(f"Base vars available: {base_vars}")

    # Final channel list
    var_names = (base_vars +
                 ["wind_mag", "wind_dir", "rh", "vpd",
                  "hour_sin_ist", "hour_cos_ist"])
    n_ch = len(var_names)
    log.info(f"Total channels: {n_ch}  → {var_names}")

    out = np.zeros((n_t, n_ch, n_lat, n_lon), dtype=np.float32)

    for ti in range(n_t):
        tu = int(ts_unix[ti])

        # Temporal interpolation: bracket ERA5 hourly frames
        lo = max(0, int(np.searchsorted(era5_unix, tu, side="right")) - 1)
        hi = min(lo + 1, len(era5_unix) - 1)
        span = era5_unix[hi] - era5_unix[lo]
        alpha = float(tu - era5_unix[lo]) / span if span > 0 else 0.0

        # Interpolate base variables
        for ci, var in enumerate(base_vars):
            arr_lo = ds[var].isel(valid_time=lo).values.astype(float)
            arr_hi = ds[var].isel(valid_time=hi).values.astype(float)
            field  = (1.0 - alpha) * arr_lo + alpha * arr_hi
            out[ti, ci] = interp_field(field, src_lats, src_lons,
                                       tgt_lats, tgt_lons).astype(np.float32)

        # Derived variables
        idx = {v: i for i, v in enumerate(base_vars)}
        u10 = out[ti, idx["u10"]] if "u10" in idx else np.zeros((n_lat, n_lon))
        v10 = out[ti, idx["v10"]] if "v10" in idx else np.zeros((n_lat, n_lon))
        t2m = out[ti, idx["t2m"]] if "t2m" in idx else np.full((n_lat,n_lon), 300.0)
        d2m = out[ti, idx["d2m"]] if "d2m" in idx else np.full((n_lat,n_lon), 285.0)

        nb = len(base_vars)
        out[ti, nb+0] = np.sqrt(u10**2 + v10**2)
        out[ti, nb+1] = np.degrees(np.arctan2(v10, u10)) % 360
        rh_  = rh(t2m, d2m)
        out[ti, nb+2] = rh_
        out[ti, nb+3] = vpd(t2m, rh_)

        # IST hour encoding  — use IST, not UTC
        ist_h  = float(ist_hrs[ti])
        angle  = 2.0 * np.pi * ist_h / 24.0
        out[ti, nb+4] = float(np.sin(angle))
        out[ti, nb+5] = float(np.cos(angle))

        if ti % 20 == 0 or ti == n_t - 1:
            log.info(f"  [{ti+1:4d}/{n_t}] {ts_ist[ti]}  "
                     f"wmag={float(np.mean(out[ti,nb])):.1f}  "
                     f"rh={float(np.mean(rh_)):.0f}%  "
                     f"vpd={float(np.mean(out[ti,nb+3])):.2f}kPa")

    # NaN audit
    nan_n   = int(np.isnan(out).sum())
    nan_pct = 100.0 * nan_n / out.size
    log.info(f"ERA5 shape: {out.shape}  NaN: {nan_n} ({nan_pct:.3f}%)")
    if nan_n > 0:
        log.warning(f"Filling {nan_n:,} residual NaN with channel means")
        for ci in range(n_ch):
            ch = out[:, ci]
            cm = float(np.nanmean(ch))
            out[:, ci] = np.where(np.isnan(ch), cm, ch)

    np.save(os.path.join(OUT_DIR, "era5_processed.npy"), out)
    np.save(os.path.join(OUT_DIR, "era5_varnames.npy"),  np.array(var_names))
    log.info(f"Saved: era5_processed.npy  shape={out.shape}")
    log.info(f"       era5_varnames.npy   vars={var_names}")
    log.info("Step 2 complete ✓")


if __name__ == "__main__":
    main()


