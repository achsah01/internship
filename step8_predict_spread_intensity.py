

"""
step8_predict_spread_intensity.py  
════════════════════════════════════════════════════════════════════════════


PIPELINE:
  INSAT fire mask (T-1, T)
  ERA5 meteorology (T-1, T)
        ↓
  Stage 1: Spread Classifier (season-specific XGBoost, 8 directions)
        ↓
  Spread probabilities → predicted T+1 fire mask
        ↓
  Stage 2: Intensity Regressor (season-specific XGBoost)
        ↓
  FRP map (MW) for every fire cell at T+1


════════════════════════════════════════════════════════════════════════════
"""

import os, logging, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import pandas as pd
from scipy.spatial import cKDTree

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
PRED_DIR = os.path.join(OUT_DIR, "predictions")
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUT_DIR, "logs", "step8.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

DIR_ORDER = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIRS = {
    "N" : (+1,  0), "NE": (+1, +1), "E" : ( 0, +1), "SE": (-1, +1),
    "S" : (-1,  0), "SW": (-1, -1), "W" : ( 0, -1), "NW": (+1, -1),
}
DIR_DELTA = DIRS  # alias

SPREAD_THRESHOLD_DEFAULT = 0.35   # fallback if threshold file missing


# ══════════════════════════════════════════════════════════════════════════
# Feature builders (mirrors step4 + step5a/5b rich features)
# ══════════════════════════════════════════════════════════════════════════

def fire_persist_age(mask, t, i, j, max_back=10):
    persist = 0
    for back in range(t - 1, max(t - max_back - 1, -1), -1):
        if mask[back, i, j] == 1:
            persist += 1
        else:
            break
    steps_back = min(t, 5)
    age = sum(int(mask[t - s - 1, i, j]) for s in range(steps_back)) / max(steps_back, 1)
    return min(persist, 10), age


def nbr_max_ring(mask, t, i, j, n_lat, n_lon, radius=2):
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            if di == 0 and dj == 0:
                continue
            ni, nj = i + di, j + dj
            if 0 <= ni < n_lat and 0 <= nj < n_lon:
                if mask[t, ni, nj] == 1:
                    return 1.0
    return 0.0


def build_base_feature_vector(mask, era5, era5_list, t_t, i, j, n_lat, n_lon,
                               season_val, lat_norm_i, lon_norm_j):
    """Build the same base feature vector as step4."""
    t_m1 = t_t - 1
    m_tm1 = mask[t_m1].astype(np.float32) if t_m1 >= 0 else np.zeros((n_lat, n_lon), np.float32)
    m_t   = mask[t_t].astype(np.float32)

    new_at_t = (m_t == 1) & (m_tm1 == 0)

    feat = []

    # A. Fire state
    persist, age = fire_persist_age(mask, t_t, i, j)
    feat.extend([float(m_tm1[i, j]), 1.0, float(persist), float(age)])

    # B. Neighbourhood at T
    nbr_sum_t = 0
    for d in DIR_ORDER:
        di, dj = DIRS[d]
        ni, nj = i + di, j + dj
        v = 0.0
        if 0 <= ni < n_lat and 0 <= nj < n_lon:
            v = float(m_t[ni, nj])
        feat.append(v)
        nbr_sum_t += v

    # C. Neighbourhood at T-1
    nbr_sum_tm1 = 0
    for d in DIR_ORDER:
        di, dj = DIRS[d]
        ni, nj = i + di, j + dj
        v = 0.0
        if 0 <= ni < n_lat and 0 <= nj < n_lon:
            v = float(m_tm1[ni, nj])
        feat.append(v)
        nbr_sum_tm1 += v

    # D. Spread momentum
    for d in DIR_ORDER:
        di, dj = DIRS[d]
        ni, nj = i + di, j + dj
        if 0 <= ni < n_lat and 0 <= nj < n_lon:
            spread_from = float(bool(new_at_t[i, j]) and m_tm1[ni, nj] == 1)
        else:
            spread_from = 0.0
        feat.append(spread_from)

    # E. Aggregates
    feat.extend([nbr_sum_t, nbr_sum_tm1, nbr_sum_t - nbr_sum_tm1,
                 nbr_max_ring(mask, t_t, i, j, n_lat, n_lon)])

    # F. ERA5 at T
    for ci in range(len(era5_list)):
        feat.append(float(era5[t_t, ci, i, j]))

    # G. ERA5 delta
    def e(ti, name):
        if name in era5_list:
            return float(era5[ti, era5_list.index(name), i, j])
        return 0.0

    for vname in ["u10", "v10", "t2m", "wind_mag", "rh"]:
        feat.append(e(t_t, vname) - e(t_m1 if t_m1 >= 0 else 0, vname))

    # H. Interactions
    u10_v  = e(t_t, "u10")
    v10_v  = e(t_t, "v10")
    wmag_v = e(t_t, "wind_mag")
    vpd_v  = e(t_t, "vpd")
    feat.extend([u10_v * float(m_tm1[i, j]),
                 v10_v * float(m_tm1[i, j]),
                 wmag_v * nbr_sum_t,
                 vpd_v  * nbr_sum_t])

    # I. Position
    feat.extend([lat_norm_i, lon_norm_j])

    # J. Season
    feat.append(season_val)

    return np.array(feat, dtype=np.float32), nbr_sum_t


def build_rich_extra(mask, era5, era5_list, t_t, i, j, n_lat, n_lon,
                     wind_u_idx, wind_v_idx, rh_idx, vpd_idx, swvl1_idx):
    """Rich spatial extras matching step5a/5b."""
    extra = []

    # 3×3 at T and T-1
    for lag in [0, -1]:
        t_k = t_t + lag
        m = mask[t_k] if 0 <= t_k < len(mask) else np.zeros((n_lat, n_lon), np.uint8)
        r0, r1 = max(0, i-1), min(n_lat, i+2)
        c0, c1 = max(0, j-1), min(n_lon, j+2)
        patch = m[r0:r1, c0:c1].astype(np.float32)
        pp = np.zeros(9, dtype=np.float32)
        pp[:patch.size] = patch.flatten()
        extra.extend(pp.tolist())

    # 5×5 density
    r0_5, r1_5 = max(0, i-2), min(n_lat, i+3)
    c0_5, c1_5 = max(0, j-2), min(n_lon, j+3)
    bp = mask[t_t][r0_5:r1_5, c0_5:c1_5].astype(float)
    extra.append(float(bp.sum() / max(bp.size, 1)))

    # Wind alignment
    if wind_u_idx is not None and wind_v_idx is not None:
        u = float(era5[t_t, wind_u_idx, i, j])
        v = float(era5[t_t, wind_v_idx, i, j])
        for dname in DIR_ORDER:
            di, dj = DIR_DELTA[dname]
            d_len = max(np.sqrt(di**2 + dj**2), 1e-6)
            extra.append(float((u * dj + v * di) / d_len))
    else:
        extra.extend([0.0] * 8)

    # Neighbor ERA5 per direction
    for dname in DIR_ORDER:
        di, dj = DIR_DELTA[dname]
        ni, nj = i + di, j + dj
        if 0 <= ni < n_lat and 0 <= nj < n_lon:
            for idx_var in [wind_u_idx, wind_v_idx, vpd_idx, rh_idx]:
                extra.append(float(era5[t_t, idx_var, ni, nj]) if idx_var is not None else 0.0)
        else:
            extra.extend([0.0] * 4)

    # swvl1, log cluster, perimeter
    extra.append(float(era5[t_t, swvl1_idx, i, j]) if swvl1_idx is not None else 0.0)
    extra.append(float(np.log1p(mask[t_t].sum())))
    nbr_nf = sum(
        1 for ddi in [-1,0,1] for ddj in [-1,0,1]
        if not (ddi==0 and ddj==0)
        and 0 <= i+ddi < n_lat and 0 <= j+ddj < n_lon
        and mask[t_t][i+ddi, j+ddj] == 0
    )
    extra.append(nbr_nf / 8.0)

    return np.array(extra, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════
# Intensity feature builder (mirrors step6 logic)
# ══════════════════════════════════════════════════════════════════════════

def build_intensity_feature(mask, era5, era5_list, ts_unix, ist_hours, sf,
                             t_k, i, j, n_lat, n_lon,
                             wind_u_idx, wind_v_idx, rh_idx, vpd_idx, swvl1_idx,
                             spread_probs_cell,
                             brightness_proxy=330.0, bright31_proxy=295.0):
    """
    Build intensity feature vector for a single cell at time t_k.
    spread_probs_cell: [8] predicted spread probabilities from spread model.
    For inference on predicted spread cells, use default brightness proxies.
    """
    era5_feat = era5[t_k, :, i, j].astype(np.float32)

    # INSAT fire state
    fire_at_cell = float(mask[t_k, i, j])
    fire_tm1     = float(mask[t_k-1, i, j]) if t_k > 0 else 0.0
    persist, age = fire_persist_age(mask, t_k, i, j) if t_k > 0 else (0, 0.0)

    # Neighbourhood
    r0_3, r1_3 = max(0,i-1), min(n_lat,i+2)
    c0_3, c1_3 = max(0,j-1), min(n_lon,j+2)
    nbr3   = float(mask[t_k][r0_3:r1_3, c0_3:c1_3].sum())
    r0_5, r1_5 = max(0,i-2), min(n_lat,i+3)
    c0_5, c1_5 = max(0,j-2), min(n_lon,j+3)
    nbr5   = float(mask[t_k][r0_5:r1_5, c0_5:c1_5].sum())
    den5   = nbr5 / max((r1_5-r0_5)*(c1_5-c0_5), 1)

    # Cluster
    cs    = float(mask[t_k].sum())
    log_cs = float(np.log1p(cs))

    # Area proxy
    area_deg2 = cs * (0.045**2)

    # Distance to centroid (approximate)
    fire_pos = np.argwhere(mask[t_k] == 1)
    if len(fire_pos) > 0:
        centroid = fire_pos.mean(axis=0)
        dc = float(np.sqrt((i - centroid[0])**2 + (j - centroid[1])**2))
    else:
        dc = 0.0

    # Perimeter
    nbr_nf = sum(
        1 for di in [-1,0,1] for dj in [-1,0,1]
        if not(di==0 and dj==0)
        and 0<=i+di<n_lat and 0<=j+dj<n_lon
        and mask[t_k][i+di,j+dj]==0
    )
    is_perim = float(nbr_nf > 0)

    # Temporal
    ist_h  = float(ist_hours[t_k])
    angle  = 2.0 * np.pi * ist_h / 24.0
    # Use day_of_year from unix ts
    import datetime as _dt
    doy = float(_dt.datetime.utcfromtimestamp(int(ts_unix[t_k])).timetuple().tm_yday)

    is_oct_nov = float(sf[t_k])

    # Spread strength (sum of spread probs = fire aggressiveness proxy)
    spread_strength = float(spread_probs_cell.sum())

    extra = np.array([
        brightness_proxy, bright31_proxy, 0.44 * 0.38,   # VIIRS intrinsic proxies
        fire_at_cell, fire_tm1,
        float(persist), float(age),
        nbr3, nbr5, den5,
        cs, log_cs,
        area_deg2, dc, is_perim,
        ist_h, float(np.sin(angle)), float(np.cos(angle)), doy,
        is_oct_nov,
    ], dtype=np.float32)

    # NOTE: step6 frp_feature_names = era5_list + extra_names (20 extras)
    # We add spread_strength as an ADDITIONAL feature here — must match
    # what step7 model expects. If step7 was trained WITHOUT spread_strength,
    # drop it; if you re-train step7 WITH it, include it.
    # Default: include for richer inference, with flag to toggle.
    feat = np.concatenate([era5_feat, extra])
    return feat.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════
# Model loaders
# ══════════════════════════════════════════════════════════════════════════

def load_spread_models(season_key):
    """Load 8-direction spread classifiers + scaler + thresholds."""
    mdl_dir = os.path.join(OUT_DIR, f"models_{season_key}")
    if not os.path.isdir(mdl_dir):
        log.error(f"Spread model dir not found: {mdl_dir}")
        return None, None, None

    scaler_path = os.path.join(mdl_dir, f"scaler_{season_key}.joblib")
    thresh_path = os.path.join(mdl_dir, f"thresholds_{season_key}.npy")

    if not os.path.exists(scaler_path):
        log.error(f"Scaler not found: {scaler_path}")
        return None, None, None

    scaler     = joblib.load(scaler_path)
    thresholds = np.load(thresh_path) if os.path.exists(thresh_path) else \
                 np.full(8, SPREAD_THRESHOLD_DEFAULT)

    models = []
    for d in DIR_ORDER:
        mp = os.path.join(mdl_dir, f"xgb_{d}.joblib")
        if os.path.exists(mp):
            models.append(joblib.load(mp))
        else:
            log.warning(f"Missing spread model: {mp}")
            models.append(None)

    log.info(f"Loaded spread models for {season_key}  "
             f"({sum(m is not None for m in models)}/8 directions)")
    return models, scaler, thresholds


def load_intensity_model(season_key):
    """Load FRP intensity regressor + scaler."""
    mdl_dir    = os.path.join(OUT_DIR, "frp_models")
    model_path = os.path.join(mdl_dir, f"xgb_frp_{season_key}.joblib")
    scaler_path= os.path.join(mdl_dir, f"scaler_frp_{season_key}.joblib")

    if not os.path.exists(model_path):
        log.warning(f"Intensity model not found: {model_path}  (intensity will be 0)")
        return None, None

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    log.info(f"Loaded intensity model for {season_key}")
    return model, scaler


# ══════════════════════════════════════════════════════════════════════════
# Single-triplet inference
# ══════════════════════════════════════════════════════════════════════════

def predict_triplet(k, mask, era5, era5_list, ts_unix, ist_hours, sf,
                    lats, lons, spread_models, spread_scaler, spread_thresholds,
                    intensity_model, intensity_scaler,
                    fnames_rich, n_feat_rich):
    """
    Full inference for triplet centered at index k.
    Returns: spread_probs [n_lat,n_lon,8], pred_mask_tp1 [n_lat,n_lon], pred_frp [n_lat,n_lon]
    """
    n_lat, n_lon = len(lats), len(lons)
    t_t  = k
    t_m1 = k - 1

    lat_norm = (lats - lats.mean()) / (lats.std() + 1e-8)
    lon_norm = (lons - lons.mean()) / (lons.std() + 1e-8)

    era5_list_arr = list(era5_list)

    # ERA5 variable indices for rich features
    def idx_of(name):
        return era5_list_arr.index(name) if name in era5_list_arr else None

    wind_u_idx = idx_of("u10")
    wind_v_idx = idx_of("v10")
    rh_idx     = idx_of("rh")
    vpd_idx    = idx_of("vpd")
    swvl1_idx  = idx_of("swvl1")

    season_val   = float(sf[t_t])
    fire_pos     = np.argwhere(mask[t_t] == 1)

    spread_probs = np.zeros((n_lat, n_lon, 8), dtype=np.float32)
    pred_mask_tp1 = mask[t_t].copy().astype(np.uint8)   # starts with current fires
    pred_frp     = np.zeros((n_lat, n_lon), dtype=np.float32)

    if len(fire_pos) == 0:
        return spread_probs, pred_mask_tp1, pred_frp

    # ── Stage 1: Spread prediction ─────────────────────────────────────
    feature_rows = []
    valid_cells  = []

    for (i, j) in fire_pos:
        if i < 2 or i >= n_lat-2 or j < 2 or j >= n_lon-2:
            continue

        base_feat, nbr_sum_t = build_base_feature_vector(
            mask, era5, era5_list_arr, t_t, i, j, n_lat, n_lon,
            season_val, float(lat_norm[i]), float(lon_norm[j])
        )
        rich_extra = build_rich_extra(
            mask, era5, era5_list_arr, t_t, i, j, n_lat, n_lon,
            wind_u_idx, wind_v_idx, rh_idx, vpd_idx, swvl1_idx
        )
        feat_rich = np.concatenate([base_feat, rich_extra])

        # Pad/trim to match training feature count
        if n_feat_rich is not None and len(feat_rich) != n_feat_rich:
            if len(feat_rich) < n_feat_rich:
                feat_rich = np.pad(feat_rich, (0, n_feat_rich - len(feat_rich)))
            else:
                feat_rich = feat_rich[:n_feat_rich]

        feature_rows.append(feat_rich)
        valid_cells.append((i, j))

    if not feature_rows:
        return spread_probs, pred_mask_tp1, pred_frp

    X_batch = np.array(feature_rows, dtype=np.float32)
    if spread_scaler is not None:
        X_batch_sc = spread_scaler.transform(X_batch)
    else:
        X_batch_sc = X_batch

    # Get spread probs from each direction model
    cell_spread_probs = np.zeros((len(valid_cells), 8), dtype=np.float32)
    for k_d, (d, model) in enumerate(zip(DIR_ORDER, spread_models)):
        if model is None:
            continue
        try:
            probs = model.predict_proba(X_batch_sc)[:, 1]
            cell_spread_probs[:, k_d] = probs.astype(np.float32)
        except Exception as e:
            log.warning(f"Spread model {d} prediction failed: {e}")

    # Write spread probs and update predicted mask
    for idx_c, (i, j) in enumerate(valid_cells):
        spread_probs[i, j, :] = cell_spread_probs[idx_c]
        for k_d, d in enumerate(DIR_ORDER):
            if cell_spread_probs[idx_c, k_d] >= float(spread_thresholds[k_d]):
                di, dj = DIRS[d]
                ni, nj = i + di, j + dj
                if 0 <= ni < n_lat and 0 <= nj < n_lon:
                    pred_mask_tp1[ni, nj] = 1

    # ── Stage 2: Intensity prediction for all T+1 fire cells ───────────
    if intensity_model is None:
        return spread_probs, pred_mask_tp1, pred_frp

    tp1_fire_pos = np.argwhere(pred_mask_tp1 == 1)
    intensity_rows = []
    intensity_cells = []

    for (i, j) in tp1_fire_pos:
        # Use spread probs from current cell if available, else zeros
        sp_cell = spread_probs[i, j, :] if mask[t_t, i, j] == 1 else \
                  np.zeros(8, dtype=np.float32)

        # For newly spread cells, use t_t features (best available)
        t_for_feat = t_t
        feat_int = build_intensity_feature(
            mask, era5, era5_list_arr, ts_unix, ist_hours, sf,
            t_for_feat, i, j, n_lat, n_lon,
            wind_u_idx, wind_v_idx, rh_idx, vpd_idx, swvl1_idx,
            sp_cell
        )
        intensity_rows.append(feat_int)
        intensity_cells.append((i, j))

    if intensity_rows:
        X_int = np.array(intensity_rows, dtype=np.float32)

        # Trim/pad to match intensity model's expected feature count
        expected_n_feat = None
        if intensity_scaler is not None:
            try:
                expected_n_feat = intensity_scaler.n_features_in_
            except Exception:
                pass

        if expected_n_feat is not None:
            if X_int.shape[1] < expected_n_feat:
                X_int = np.pad(X_int, ((0,0),(0,expected_n_feat-X_int.shape[1])))
            elif X_int.shape[1] > expected_n_feat:
                X_int = X_int[:, :expected_n_feat]

        if intensity_scaler is not None:
            X_int_sc = intensity_scaler.transform(X_int)
        else:
            X_int_sc = X_int

        try:
            log_frp_pred = intensity_model.predict(X_int_sc)
            raw_frp_pred = np.expm1(log_frp_pred).clip(0, None)
            for idx_c, (i, j) in enumerate(intensity_cells):
                pred_frp[i, j] = float(raw_frp_pred[idx_c])
        except Exception as e:
            log.warning(f"Intensity prediction failed: {e}")

    return spread_probs, pred_mask_tp1, pred_frp


# ══════════════════════════════════════════════════════════════════════════
# VIIRS ground-truth FRP map builder
# ══════════════════════════════════════════════════════════════════════════

def build_viirs_frp_map(viirs_df, lats, lons, ts_unix_k, window_sec=1800):
    """
    Build a FRP map from VIIRS for a given timestamp window.
    Returns [n_lat, n_lon] float32 FRP map (0 where no VIIRS fire).
    """
    n_lat, n_lon = len(lats), len(lons)
    frp_map = np.zeros((n_lat, n_lon), dtype=np.float32)

    if viirs_df is None or len(viirs_df) == 0:
        return frp_map

    t_min = ts_unix_k - window_sec
    t_max = ts_unix_k + window_sec
    mask_t = (viirs_df["unix_ts"] >= t_min) & (viirs_df["unix_ts"] <= t_max)
    sub = viirs_df[mask_t]

    if len(sub) == 0:
        return frp_map

    for _, row in sub.iterrows():
        lat_v, lon_v = float(row["latitude"]), float(row["longitude"])
        gi = int(np.argmin(np.abs(lats - lat_v)))
        gj = int(np.argmin(np.abs(lons - lon_v)))
        if 0 <= gi < n_lat and 0 <= gj < n_lon:
            frp_map[gi, gj] = max(frp_map[gi, gj], float(row["frp"]))

    return frp_map


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 70)
    log.info("FIRA v3 — FULL INFERENCE PIPELINE (Spread + Intensity)")
    log.info("=" * 70)

    # ── Load grid and aligned arrays ──────────────────────────────────────
    g      = np.load(os.path.join(OUT_DIR, "grid.npz"))
    lats   = g["lats"].astype(float)
    lons   = g["lons"].astype(float)
    n_lat, n_lon = int(g["n_lat"]), int(g["n_lon"])

    mask     = np.load(os.path.join(OUT_DIR, "mask_aligned.npy"))
    era5     = np.load(os.path.join(OUT_DIR, "era5_aligned.npy"))
    ts_unix  = np.load(os.path.join(OUT_DIR, "ts_aligned.npy"))
    ist_arr  = np.load(os.path.join(OUT_DIR, "ist_aligned.npy"), allow_pickle=True)
    ist_hrs  = np.load(os.path.join(OUT_DIR, "ist_hours_aligned.npy"))
    sf       = np.load(os.path.join(OUT_DIR, "season_aligned.npy"))
    era5_vn  = np.load(os.path.join(OUT_DIR, "era5_varnames.npy"), allow_pickle=True)
    trips    = np.load(os.path.join(OUT_DIR, "valid_triplets.npy"))

    log.info(f"Grid: {n_lat}×{n_lon}  Timestamps: {len(ts_unix)}")
    log.info(f"Valid triplets: {len(trips)}")

    # ── Load rich feature name count (to match spread model) ─────────────
    n_feat_rich_apr = n_feat_rich_oct = None
    for season_key in ["apr_may", "oct_nov"]:
        fn_path = os.path.join(OUT_DIR, f"models_{season_key}",
                               "feature_names_rich.npy")
        if os.path.exists(fn_path):
            fnames = np.load(fn_path, allow_pickle=True)
            if season_key == "apr_may":
                n_feat_rich_apr = len(fnames)
            else:
                n_feat_rich_oct = len(fnames)
            log.info(f"  {season_key} rich features: {len(fnames)}")

    # ── Load models per season ────────────────────────────────────────────
    spread_models_apr, spread_scaler_apr, spread_thresh_apr = load_spread_models("apr_may")
    spread_models_oct, spread_scaler_oct, spread_thresh_oct = load_spread_models("oct_nov")
    intensity_model_apr, intensity_scaler_apr = load_intensity_model("apr_may")
    intensity_model_oct, intensity_scaler_oct = load_intensity_model("oct_nov")

    # ── Load VIIRS CSV for ground-truth FRP overlay ───────────────────────
    viirs_csv = os.path.join(BASE_DIR, "data", "viirs", "fire_archive_SV-C2_751334.csv")
    viirs_df  = None
    if os.path.exists(viirs_csv):
        log.info("Loading VIIRS CSV for ground-truth FRP overlay...")
        vdf = pd.read_csv(viirs_csv,sep=';', low_memory=False)
        vdf = vdf[
            (vdf["latitude"]  >= 27.0) & (vdf["latitude"]  <= 33.0) &
            (vdf["longitude"] >= 73.8) & (vdf["longitude"] <= 78.0) &
            (vdf["confidence"].isin(["n", "h"])) &
            (vdf["type"] == 0) &
            (vdf["frp"] > 0)
        ].copy()
        vdf["acq_date"]    = pd.to_datetime(vdf["acq_date"], dayfirst=False)
        vdf["acq_time_str"]= vdf["acq_time"].astype(str).str.zfill(4)
        vdf["acq_datetime"]= pd.to_datetime(
            vdf["acq_date"].dt.strftime("%Y-%m-%d") + " " +
            vdf["acq_time_str"].str[:2] + ":" + vdf["acq_time_str"].str[2:],
            utc=True
        )
        vdf["unix_ts"] = vdf["acq_datetime"].astype(np.int64) // 1_000_000_000
        viirs_df = vdf
        log.info(f"VIIRS loaded: {len(viirs_df):,} records (confidence n/h, type 0)")
    else:
        log.warning(f"VIIRS CSV not found at {viirs_csv} — ground-truth FRP maps will be empty")

    # ── Run inference on all valid triplets ───────────────────────────────
    batch_spread = []
    batch_pred_mask = []
    batch_pred_frp  = []
    batch_true_mask = []
    batch_true_frp  = []
    batch_meta_list = []

    for trip_i, k in enumerate(trips):
        k = int(k)
        season_val = int(sf[k])
        season_str = "oct_nov" if season_val == 1 else "apr_may"
        ist_str    = str(ist_arr[k])

        # Select models
        if season_val == 0:
            s_models = spread_models_apr
            s_scaler = spread_scaler_apr
            s_thresh = spread_thresh_apr
            i_model  = intensity_model_apr
            i_scaler = intensity_scaler_apr
            n_feat_r = n_feat_rich_apr
        else:
            s_models = spread_models_oct
            s_scaler = spread_scaler_oct
            s_thresh = spread_thresh_oct
            i_model  = intensity_model_oct
            i_scaler = intensity_scaler_oct
            n_feat_r = n_feat_rich_oct

        if s_models is None:
            continue

        # Run inference
        spread_probs, pred_mask_tp1, pred_frp = predict_triplet(
            k, mask, era5, era5_vn, ts_unix, ist_hrs, sf,
            lats, lons, s_models, s_scaler, s_thresh,
            i_model, i_scaler, list(), n_feat_r
        )

        # Ground truth: T+1 INSAT mask
        true_mask_tp1 = mask[k+1].copy()

        # Ground truth: VIIRS FRP near T+1 timestamp
        true_frp = build_viirs_frp_map(viirs_df, lats, lons, int(ts_unix[k+1]))

        # Save per-triplet
        ts_tag = ist_str[:16].replace(":", "").replace("T", "_")
        np.save(os.path.join(PRED_DIR, f"pred_{ts_tag}_spread.npy"),   spread_probs)
        np.save(os.path.join(PRED_DIR, f"pred_{ts_tag}_mask_tp1.npy"), pred_mask_tp1)
        np.save(os.path.join(PRED_DIR, f"pred_{ts_tag}_frp.npy"),      pred_frp)

        meta_d = dict(
            triplet_k   = k,
            season      = season_str,
            ist_tm1     = str(ist_arr[k-1]),
            ist_t       = str(ist_arr[k]),
            ist_tp1     = str(ist_arr[k+1]),
            fire_count_t   = int(mask[k].sum()),
            fire_count_tp1_true = int(true_mask_tp1.sum()),
            fire_count_tp1_pred = int(pred_mask_tp1.sum()),
            frp_max_true  = float(true_frp.max()),
            frp_max_pred  = float(pred_frp.max()),
            frp_mean_fire = float(pred_frp[pred_mask_tp1==1].mean()) if pred_mask_tp1.sum() > 0 else 0.0,
        )
        with open(os.path.join(PRED_DIR, f"pred_{ts_tag}_meta.json"), "w") as f:
            json.dump(meta_d, f, indent=2)

        # Accumulate batch
        batch_spread.append(spread_probs)
        batch_pred_mask.append(pred_mask_tp1)
        batch_pred_frp.append(pred_frp)
        batch_true_mask.append(true_mask_tp1)
        batch_true_frp.append(true_frp)
        batch_meta_list.append(meta_d)

        if (trip_i + 1) % 10 == 0 or trip_i == len(trips)-1:
            log.info(f"  [{trip_i+1:3d}/{len(trips)}]  {ist_str[:16]}  "
                     f"fires@T={mask[k].sum():3d}  "
                     f"pred@T+1={pred_mask_tp1.sum():3d}  "
                     f"true@T+1={true_mask_tp1.sum():3d}  "
                     f"FRP_max={pred_frp.max():.1f}MW")

    if not batch_spread:
        log.error("No predictions generated — check model paths")
        return

    # ── Save batch arrays ─────────────────────────────────────────────────
    np.save(os.path.join(PRED_DIR, "batch_spread_probs.npy"),
            np.array(batch_spread,    dtype=np.float32))
    np.save(os.path.join(PRED_DIR, "batch_pred_mask.npy"),
            np.array(batch_pred_mask, dtype=np.uint8))
    np.save(os.path.join(PRED_DIR, "batch_pred_frp.npy"),
            np.array(batch_pred_frp,  dtype=np.float32))
    np.save(os.path.join(PRED_DIR, "batch_true_mask.npy"),
            np.array(batch_true_mask, dtype=np.uint8))
    np.save(os.path.join(PRED_DIR, "batch_true_frp.npy"),
            np.array(batch_true_frp,  dtype=np.float32))

    with open(os.path.join(PRED_DIR, "batch_meta.json"), "w") as f:
        json.dump(batch_meta_list, f, indent=2)

    # ── Batch evaluation summary ──────────────────────────────────────────
    pred_arr  = np.array(batch_pred_mask, dtype=np.uint8)
    true_arr  = np.array(batch_true_mask, dtype=np.uint8)

    tp = int(((pred_arr==1) & (true_arr==1)).sum())
    fp = int(((pred_arr==1) & (true_arr==0)).sum())
    fn = int(((pred_arr==0) & (true_arr==1)).sum())
    tn = int(((pred_arr==0) & (true_arr==0)).sum())

    prec = tp / max(tp+fp, 1)
    rec  = tp / max(tp+fn, 1)
    f1   = 2*prec*rec / max(prec+rec, 1e-9)

    log.info("\n" + "="*60)
    log.info("BATCH SPREAD PREDICTION SUMMARY (pixel-level)")
    log.info(f"  Triplets      : {len(batch_spread)}")
    log.info(f"  TP={tp:,}  FP={fp:,}  FN={fn:,}  TN={tn:,}")
    log.info(f"  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")

    # FRP evaluation (where VIIRS truth available)
    true_frp_arr = np.array(batch_true_frp, dtype=np.float32)
    pred_frp_arr = np.array(batch_pred_frp, dtype=np.float32)
    viirs_mask   = true_frp_arr > 0
    if viirs_mask.sum() > 10:
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        y_t = true_frp_arr[viirs_mask]
        y_p = pred_frp_arr[viirs_mask]
        rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
        mae  = float(mean_absolute_error(y_t, y_p))
        r    = float(np.corrcoef(y_t, y_p)[0,1]) if len(y_t) > 1 else 0.0
        log.info(f"\nFRP vs VIIRS (n={viirs_mask.sum():,} pixels):")
        log.info(f"  RMSE={rmse:.1f}MW  MAE={mae:.1f}MW  PearsonR={r:.4f}")
    else:
        log.info("\nInsufficient VIIRS-matched pixels for FRP evaluation")

    log.info(f"\nSaved {len(batch_spread)} triplet predictions → {PRED_DIR}")
    log.info("Step 8 complete ✓")


if __name__ == "__main__":
    main()