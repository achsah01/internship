
"""
step6_build_frp_dataset.py  
════════════════════════════════════════════════════════════════════════════
Builds frp_X_combined.npy, frp_y_combined.npy (APR+OCT merged).
Also saves per-season files for reference.

════════════════════════════════════════════════════════════════════════════
"""

import os, logging, warnings, datetime
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.ndimage import label as scipy_label

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUT_DIR, "logs", "step6.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

LAT_MIN, LAT_MAX = 27.0, 33.0
LON_MIN, LON_MAX = 73.8, 78.0
SEASON_MONTHS    = {"apr_may": {4, 5}, "oct_nov": {10, 11}}


# ── ERA5 temporal interpolation to exact VIIRS time ───────────────────────────

def era5_at_time(era5, era5_unix, query_unix, lat_i, lon_j):
    lo    = max(0, int(np.searchsorted(era5_unix, query_unix, side="right")) - 1)
    hi    = min(lo + 1, len(era5_unix) - 1)
    span  = float(era5_unix[hi] - era5_unix[lo])
    alpha = float(np.clip((query_unix - era5_unix[lo]) / span, 0, 1)) if span > 0 else 0.0
    v_lo  = era5[lo, :, lat_i, lon_j].astype(np.float32)
    v_hi  = era5[hi, :, lat_i, lon_j].astype(np.float32)
    return (1.0 - alpha) * v_lo + alpha * v_hi


# ── Cluster geometry ──────────────────────────────────────────────────────────

def cluster_feats(mask_t, i, j):
    labeled, _ = scipy_label(mask_t)
    comp = labeled[i, j]
    if comp == 0:
        total = int(mask_t.sum())
        return float(total), float(np.log1p(total)), float(total * 0.045**2), 0.0, 1.0
    cm   = (labeled == comp)
    cs   = int(cm.sum())
    pos  = np.argwhere(cm)
    cent = pos.mean(axis=0)
    dc   = float(np.sqrt((i - cent[0])**2 + (j - cent[1])**2))
    n_lat, n_lon = mask_t.shape
    is_p = 0.0
    for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
        ni, nj = i+di, j+dj
        if not (0 <= ni < n_lat and 0 <= nj < n_lon) or mask_t[ni, nj] == 0:
            is_p = 1.0; break
    return float(cs), float(np.log1p(cs)), float(cs * 0.045**2), dc, is_p


# ── Fire persistence ──────────────────────────────────────────────────────────

def fire_persist_age(mask, ts_k, i, j):
    persist = 0
    for b in range(ts_k - 1, max(ts_k - 10, -1), -1):
        if mask[b, i, j]: persist += 1
        else: break
    steps = min(ts_k, 5)
    age   = sum(int(mask[ts_k - s - 1, i, j]) for s in range(steps))
    return min(persist, 10), float(age / max(steps, 1))


# ── Feature names ─────────────────────────────────────────────────────────────

def feature_names(era5_vars):
    return (
        list(era5_vars)
        + ["brightness", "log_brightness",     # FIX 5: log(brightness) added
           "bright_t31", "log_bright_t31",
           "pixel_area"]
        + ["fire_t", "fire_tm1",
           "fire_persist", "fire_age"]
        + ["nbr3x3", "nbr5x5", "density_5x5",
           "cluster_size", "log_cluster_size",
           "cluster_area_deg2", "dist_to_centroid", "is_perimeter"]
        + ["ist_hour", "hour_sin_ist", "hour_cos_ist",
           "doy_sin", "doy_cos",                # FIX 1: cyclic doy
           "is_oct_nov"]
    )


# ── Build one feature vector ──────────────────────────────────────────────────

def build_sample(row, lat_i, lon_j, ts_k, viirs_unix,
                 mask, era5, era5_unix, n_lat, n_lon,
                 bv_med, b31_med, ist_h, is_oct_nov):

    feat = []

    # ERA5 at exact VIIRS time (FIX 3)
    feat.extend(era5_at_time(era5, era5_unix, viirs_unix, lat_i, lon_j).tolist())

    # VIIRS channels
    def _f(v, fallback):
        try:
            x = float(v)
            return x if np.isfinite(x) else fallback
        except (TypeError, ValueError):
            return fallback

    bv  = _f(row.get("brightness"),  bv_med)
    b31 = _f(row.get("bright_t31"),  b31_med)
    pa  = _f(row.get("scan", 0.44), 0.44) * _f(row.get("track", 0.38), 0.38)

    # FIX 5: log transforms of brightness channels
    feat.extend([bv, float(np.log1p(bv)),
                 b31, float(np.log1p(b31)),
                 pa])

    # INSAT fire state — FIX 2: fire_t may be 0, never skip
    fire_t   = float(mask[ts_k,   lat_i, lon_j]) if 0 <= ts_k < len(mask) else 0.0
    fire_tm1 = float(mask[ts_k-1, lat_i, lon_j]) if ts_k > 0               else 0.0
    persist, age = fire_persist_age(mask, ts_k, lat_i, lon_j) if ts_k > 0 else (0, 0.0)
    feat.extend([fire_t, fire_tm1, float(persist), float(age)])

    # Spatial structure
    if 0 <= ts_k < len(mask):
        r0,r1 = max(0,lat_i-1), min(n_lat,lat_i+2)
        c0,c1 = max(0,lon_j-1), min(n_lon,lon_j+2)
        nbr3  = float(mask[ts_k][r0:r1, c0:c1].sum())
        r0_5,r1_5 = max(0,lat_i-2), min(n_lat,lat_i+3)
        c0_5,c1_5 = max(0,lon_j-2), min(n_lon,lon_j+3)
        p5    = mask[ts_k][r0_5:r1_5, c0_5:c1_5].astype(float)
        nbr5  = float(p5.sum())
        den5  = float(p5.sum() / max(p5.size, 1))
        cs, log_cs, area, dc, is_p = cluster_feats(mask[ts_k], lat_i, lon_j)
    else:
        nbr3 = nbr5 = den5 = cs = log_cs = area = dc = is_p = 0.0
    feat.extend([nbr3, nbr5, den5, cs, log_cs, area, dc, is_p])

    # Temporal / diurnal / season
    angle_h = 2.0 * np.pi * ist_h / 24.0
    dt_utc  = datetime.datetime.utcfromtimestamp(int(viirs_unix))
    doy     = float(dt_utc.timetuple().tm_yday)
    angle_d = 2.0 * np.pi * doy / 365.0   # FIX 1: cyclic

    feat.extend([
        ist_h,
        float(np.sin(angle_h)), float(np.cos(angle_h)),
        float(np.sin(angle_d)), float(np.cos(angle_d)),
        float(is_oct_nov),
    ])

    return np.array(feat, dtype=np.float32)


# ── Season builder ────────────────────────────────────────────────────────────

def build_season(viirs_s, season_key, mask, era5, era5_unix,
                 era5_vars, lats, lons, ts_insat, ist_hours):

    n_lat, n_lon = mask.shape[1], mask.shape[2]
    is_oct_nov   = 1.0 if season_key == "oct_nov" else 0.0
    fnames       = feature_names(list(era5_vars))
    log.info(f"Feature count: {len(fnames)}  features: {fnames}")

    lat_arr = viirs_s["latitude"].values
    lon_arr = viirs_s["longitude"].values
    lat_idx = np.argmin(np.abs(lat_arr[:,None] - lats[None,:]), axis=1)
    lon_idx = np.argmin(np.abs(lon_arr[:,None] - lons[None,:]), axis=1)

    # FIX 3: nearest slot, no gap limit
    vu_arr     = viirs_s["unix_ts"].values
    insat_idx  = np.array([int(np.argmin(np.abs(ts_insat - vu))) for vu in vu_arr])
    gaps       = np.abs(ts_insat[insat_idx] - vu_arr) / 60.0
    log.info(f"  INSAT gap: min={gaps.min():.0f}  median={np.median(gaps):.0f}  max={gaps.max():.0f} min")

    bv_med  = float(np.nanmedian(pd.to_numeric(viirs_s["brightness"],  errors="coerce").dropna()))
    b31_med = float(np.nanmedian(pd.to_numeric(viirs_s["bright_t31"], errors="coerce").dropna()))

    X_list, y_list, meta_list = [], [], []
    n_border = n_oob = n_fire1 = n_fire0 = 0

    log_every = max(1, len(viirs_s) // 10)

    for idx in range(len(viirs_s)):
        if idx % log_every == 0 and idx > 0:
            log.info(f"  {idx:,} records processed...")

        i    = int(lat_idx[idx])
        j    = int(lon_idx[idx])
        ts_k = int(insat_idx[idx])
        vu   = int(vu_arr[idx])

        if i < 2 or i >= n_lat-2 or j < 2 or j >= n_lon-2:
            n_border += 1; continue
        if vu < int(era5_unix[0]) - 7200 or vu > int(era5_unix[-1]) + 7200:
            n_oob += 1; continue

        # FIX 2: count but don't skip
        if 0 <= ts_k < len(mask) and mask[ts_k, i, j] == 1:
            n_fire1 += 1
        else:
            n_fire0 += 1

        row = viirs_s.iloc[idx].to_dict()
        ist_h = float(ist_hours[ts_k]) if 0 <= ts_k < len(ist_hours) else 0.0

        try:
            feat = build_sample(row, i, j, ts_k, vu, mask, era5, era5_unix,
                                 n_lat, n_lon, bv_med, b31_med, ist_h, is_oct_nov)
        except Exception as e:
            log.debug(f"  Sample {idx} error: {e}"); continue

        X_list.append(feat)
        y_list.append(float(np.log1p(viirs_s.iloc[idx]["frp"])))
        meta_list.append((ts_k, i, j, idx, vu))

    log.info(f"\nMatched    : {len(X_list):,}")
    log.info(f"  border   : {n_border:,}  ERA5-OOB: {n_oob:,}")
    log.info(f"  INSAT=1  : {n_fire1:,}  INSAT=0: {n_fire0:,}  (both kept — FIX 2)")

    if not X_list:
        return None, None, None, fnames

    X    = np.where(np.isfinite(np.array(X_list, np.float32)),
                    np.array(X_list, np.float32), 0.0)
    y    = np.array(y_list,    np.float32)
    meta = np.array(meta_list, np.int64)

    frp = np.expm1(y)
    log.info(f"FRP (MW): min={frp.min():.1f}  p25={np.percentile(frp,25):.1f}  "
             f"median={np.median(frp):.1f}  p75={np.percentile(frp,75):.1f}  "
             f"p95={np.percentile(frp,95):.1f}  max={frp.max():.1f}")
    log.info(f"log1p(FRP): mean={y.mean():.3f}  std={y.std():.3f}")

    return X, y, meta, fnames


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 70)
    log.info("step6_build_frp_dataset.py  v2")
    log.info("=" * 70)

    g         = np.load(os.path.join(OUT_DIR, "grid.npz"))
    lats      = g["lats"].astype(float)
    lons      = g["lons"].astype(float)
    mask      = np.load(os.path.join(OUT_DIR, "mask_aligned.npy"))
    era5      = np.load(os.path.join(OUT_DIR, "era5_aligned.npy"))
    ts_insat  = np.load(os.path.join(OUT_DIR, "ts_aligned.npy"))
    ist_hours = np.load(os.path.join(OUT_DIR, "ist_hours_aligned.npy"))
    era5_vars = np.load(os.path.join(OUT_DIR, "era5_varnames.npy"), allow_pickle=True)
    era5_unix = ts_insat.copy()

    log.info(f"Grid: {int(g['n_lat'])}×{int(g['n_lon'])}  ERA5: {era5.shape}")

    # Load VIIRS
    viirs_csv = os.path.join(BASE_DIR, "data", "viirs",
                              "fire_archive_SV-C2_751334.csv")
    df = pd.read_csv(viirs_csv,sep=';', low_memory=False)
    df.columns = df.columns.str.strip().str.lower()
    log.info(f"Raw VIIRS: {len(df):,}  Columns: {list(df.columns)}")

    df["acq_date"] = pd.to_datetime(df["acq_date"], infer_datetime_format=True)
    df["year"]     = df["acq_date"].dt.year
    df["month"]    = df["acq_date"].dt.month
    df["day"]      = df["acq_date"].dt.day
    df = df[df["year"] == 2025]
    df = df[df["month"].isin({4,5,10,11})]
    df = df[(df["latitude"] >= LAT_MIN) & (df["latitude"] <= LAT_MAX) &
            (df["longitude"] >= LON_MIN) & (df["longitude"] <= LON_MAX)]
    if "confidence" in df.columns:
        df["confidence"] = df["confidence"].astype(str).str.strip().str.lower()
        df = df[df["confidence"].isin({"n","h"})]
    if "type" in df.columns:
        df = df[df["type"] == 0]
    df["frp"] = pd.to_numeric(df["frp"], errors="coerce")
    df = df[df["frp"] > 0].dropna(subset=["frp"])

    df["acq_time"] = df["acq_time"].astype(int)
    unix_list = []
    for _, row in df.iterrows():
        h, m = row["acq_time"] // 100, row["acq_time"] % 100
        if 0 <= h <= 23 and 0 <= m <= 59:
            ts_str = f"{int(row['year']):04d}-{int(row['month']):02d}-{int(row['day']):02d} {h:02d}:{m:02d}:00"
            ts = pd.Timestamp(ts_str, tz="UTC")
            unix_list.append(int(ts.timestamp()))
        else:
            unix_list.append(-1)
    df["unix_ts"] = unix_list
    df = df[df["unix_ts"] > 0].copy()
    log.info(f"After filters: {len(df):,}")

    all_X, all_y, all_meta, feat_names_out = [], [], [], None

    for season_key, months in SEASON_MONTHS.items():
        viirs_s = df[df["month"].isin(months)].reset_index(drop=True)
        log.info(f"\n{'='*65}\n{season_key.upper()}: {len(viirs_s):,} records\n{'='*65}")

        X, y, meta, fnames = build_season(
            viirs_s, season_key, mask, era5, era5_unix,
            era5_vars, lats, lons, ts_insat, ist_hours
        )
        if X is None:
            continue

        feat_names_out = fnames
        np.save(os.path.join(OUT_DIR, f"frp_X_{season_key}.npy"),    X)
        np.save(os.path.join(OUT_DIR, f"frp_y_{season_key}.npy"),    y)
        np.save(os.path.join(OUT_DIR, f"frp_meta_{season_key}.npy"), meta)
        log.info(f"Saved frp_X_{season_key}.npy  shape={X.shape}")

        all_X.append(X); all_y.append(y); all_meta.append(meta)

    # FIX 4: combined
    if len(all_X) >= 2:
        Xc = np.vstack(all_X)
        yc = np.concatenate(all_y)
        mc = np.vstack(all_meta)
        np.save(os.path.join(OUT_DIR, "frp_X_combined.npy"),    Xc)
        np.save(os.path.join(OUT_DIR, "frp_y_combined.npy"),    yc)
        np.save(os.path.join(OUT_DIR, "frp_meta_combined.npy"), mc)
        frp_c = np.expm1(yc)
        log.info(f"\nCombined: {Xc.shape}  FRP median={np.median(frp_c):.1f}MW")

    if feat_names_out:
        np.save(os.path.join(OUT_DIR, "frp_feature_names.npy"),
                np.array(feat_names_out, dtype=object))
        log.info(f"Saved frp_feature_names.npy ({len(feat_names_out)} features)")

    log.info("\nStep 6 complete ✓")


if __name__ == "__main__":
    main()





