


"""
step4_build_features.py 
════════════════════════════════════════════════════════════════════════════
Build the 60-feature dataset from valid triplets.

FEATURE GROUPS (60 total):
─────────────────────────────────────────────────────────────────────────
A. FIRE STATE (4):
   fire_tm1        — burning at T-1?
   fire_t          — burning at T (always 1, center pixel)
   fire_persist    — consecutive steps on fire (capped at 10)
   fire_age        — fraction of past 5 steps on fire

B. 8-DIRECTION NEIGHBOURHOOD AT T (8):
   nbr_N_t ... nbr_NW_t  — neighbour burning at T for each direction

C. 8-DIRECTION NEIGHBOURHOOD AT T-1 (8):
   nbr_N_tm1 ... nbr_NW_tm1  — neighbour burning at T-1

D. SPREAD MOMENTUM (8):
   spread_from_N ... spread_from_NW  — did fire come from that direction?

E. NEIGHBOURHOOD AGGREGATES (4):
   nbr_sum_t    — total burning neighbours at T (0-8)
   nbr_sum_tm1  — total burning neighbours at T-1
   nbr_delta    — change in neighbours (T - T-1)
   nbr_max_ring — farthest burning pixel within 2-ring radius (0/1)

F. ERA5 METEOROLOGY AT T (15 variables):
   u10,v10,t2m,d2m,sp,tp,skt,ssrd,swvl1 (if available),
   wind_mag,wind_dir,rh,vpd,hour_sin_ist,hour_cos_ist

G. ERA5 DELTA (T - T-1) FOR KEY CHANNELS (5):
   Δu10, Δv10, Δt2m, Δwind_mag, Δrh  — rate of change of meteorology

H. WIND × FIRE INTERACTION (4):
   u10 × fire_tm1         — how strong is wind where fire was
   v10 × fire_tm1
   wind_mag × nbr_sum_t   — wind intensity × neighbour density
   vpd × nbr_sum_t        — fire danger index × neighbourhood

I. STATIC POSITION (2):
   lat_norm, lon_norm  — normalised grid position

J. SEASON FLAG (1):
   is_oct_nov  — 1 for Oct-Nov, 0 for Apr-May (seasonal burning pattern)
─────────────────────────────────────────────────────────────────────────
TOTAL: 4+8+8+8+4+15+5+4+2+1 = 59 features (actual count may vary
       if some ERA5 vars are missing; feature_names.npy records exact list)

TARGET: 8 binary labels [N,NE,E,SE,S,SW,W,NW]
  Positive: neighbour was NOT burning at T but IS burning at T+1

SAMPLING:
  Every fire pixel in every valid triplet becomes one sample.
  With 4 months: expect ~20,000-60,000 samples (vs 4,037 before).

════════════════════════════════════════════════════════════════════════════
"""

import os, logging
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(BASE_DIR, "outputs", "logs"), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(BASE_DIR, "outputs", "logs", "step4.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

OUT_DIR = os.path.join(BASE_DIR, "outputs")

DIR_ORDER = ["N","NE","E","SE","S","SW","W","NW"]
DIRS = {
    "N" : (+1,  0), "NE": (+1, +1), "E" : ( 0, +1), "SE": (-1, +1),
    "S" : (-1,  0), "SW": (-1, -1), "W" : ( 0, -1), "NW": (+1, -1),
}


def fire_persist_age(mask, t, i, j, max_back=10):
    """Count consecutive burning steps and fraction of last 5 steps on fire."""
    persist = 0
    for back in range(t - 1, max(t - max_back - 1, -1), -1):
        if mask[back, i, j] == 1:
            persist += 1
        else:
            break
    # Fraction of past 5 steps on fire
    steps_back = min(t, 5)
    age = sum(int(mask[t - s - 1, i, j]) for s in range(steps_back)) / max(steps_back, 1)
    return min(persist, 10), age


def nbr_max_ring(mask, t, i, j, n_lat, n_lon, radius=2):
    """Check if any pixel within 2-cell radius is on fire (excluding (i,j))."""
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            if di == 0 and dj == 0:
                continue
            ni, nj = i + di, j + dj
            if 0 <= ni < n_lat and 0 <= nj < n_lon:
                if mask[t, ni, nj] == 1:
                    return 1.0
    return 0.0


def build_features(mask, era5, era5_names, triplets, spread_counts,
                   lats, lons, season_flags):
    n_lat, n_lon = mask.shape[1], mask.shape[2]
    n_era5       = era5.shape[1]

    era5_list    = list(era5_names)

    # Helper: get ERA5 value or 0 if variable not available
    def e(ti, name, i, j):
        if name in era5_list:
            return float(era5[ti, era5_list.index(name), i, j])
        return 0.0

    # Pre-build feature names
    feat_names = (
        # A. Fire state
        ["fire_tm1","fire_t","fire_persist","fire_age"] +
        # B. Neighbourhood at T
        [f"nbr_{d}_t"   for d in DIR_ORDER] +
        # C. Neighbourhood at T-1
        [f"nbr_{d}_tm1" for d in DIR_ORDER] +
        # D. Spread momentum
        [f"spread_from_{d}" for d in DIR_ORDER] +
        # E. Neighbourhood aggregates
        ["nbr_sum_t","nbr_sum_tm1","nbr_delta","nbr_max_ring"] +
        # F. ERA5 at T (all available channels)
        era5_list +
        # G. ERA5 delta (T - T-1)
        ["d_u10","d_v10","d_t2m","d_wind_mag","d_rh"] +
        # H. Interaction features
        ["u10_x_fire_tm1","v10_x_fire_tm1",
         "wmag_x_nbr_sum","vpd_x_nbr_sum"] +
        # I. Position
        ["lat_norm","lon_norm"] +
        # J. Season
        ["is_oct_nov"]
    )
    n_feat = len(feat_names)
    log.info(f"Feature vector size: {n_feat}")

    # Precompute normalised lat/lon grids
    lat_norm = (lats - lats.mean()) / (lats.std() + 1e-8)
    lon_norm = (lons - lons.mean()) / (lons.std() + 1e-8)

    X_list, y_list, meta_list = [], [], []
    total_px = 0

    for trip_i, (k, n_spread) in enumerate(zip(triplets, spread_counts)):
        k = int(k)
        t_m1 = k - 1
        t_t  = k
        t_p1 = k + 1

        m_tm1 = mask[t_m1].astype(np.float32)
        m_t   = mask[t_t ].astype(np.float32)
        m_tp1 = mask[t_p1].astype(np.float32)

        new_at_tp1 = (m_tp1 == 1) & (m_t == 0)   # actual spread
        new_at_t   = (m_t  == 1) & (m_tm1 == 0)  # momentum signal
        season_val = float(season_flags[k])

        fire_pos = np.argwhere(m_t == 1)
        if len(fire_pos) == 0:
            continue
        total_px += len(fire_pos)

        for (i, j) in fire_pos:
            # Skip border pixels (need valid 2-ring neighbourhood)
            if i < 2 or i >= n_lat - 2 or j < 2 or j >= n_lon - 2:
                continue

            feat = np.zeros(n_feat, dtype=np.float32)
            fi = 0

            # A. Fire state
            persist, age = fire_persist_age(mask, t_t, i, j)
            feat[fi] = float(m_tm1[i, j]);    fi += 1
            feat[fi] = 1.0;                    fi += 1  # fire_t always 1
            feat[fi] = float(persist);         fi += 1
            feat[fi] = float(age);             fi += 1

            # B. Neighbourhood at T
            nbr_sum_t = 0
            for d in DIR_ORDER:
                di, dj = DIRS[d]
                v = float(m_t[i+di, j+dj])
                feat[fi] = v; fi += 1
                nbr_sum_t += v

            # C. Neighbourhood at T-1
            nbr_sum_tm1 = 0
            for d in DIR_ORDER:
                di, dj = DIRS[d]
                v = float(m_tm1[i+di, j+dj])
                feat[fi] = v; fi += 1
                nbr_sum_tm1 += v

            # D. Spread momentum
            for d in DIR_ORDER:
                di, dj = DIRS[d]
                ni, nj = i+di, j+dj
                # This pixel is NEW at T AND neighbour in direction d was burning at T-1
                spread_from = float(new_at_t[i, j] and m_tm1[ni, nj] == 1)
                feat[fi] = spread_from; fi += 1

            # E. Neighbourhood aggregates
            feat[fi] = nbr_sum_t;   fi += 1
            feat[fi] = nbr_sum_tm1; fi += 1
            feat[fi] = nbr_sum_t - nbr_sum_tm1; fi += 1
            feat[fi] = nbr_max_ring(mask, t_t, i, j, n_lat, n_lon); fi += 1

            # F. ERA5 at T (all n_era5 channels)
            for ci in range(n_era5):
                feat[fi] = float(era5[t_t, ci, i, j]); fi += 1

            # G. ERA5 delta (T - T-1)
            for vname in ["u10","v10","t2m","wind_mag","rh"]:
                curr = e(t_t, vname, i, j)
                prev = e(t_m1, vname, i, j)
                feat[fi] = curr - prev; fi += 1

            # H. Interaction features
            u10_v  = e(t_t, "u10",     i, j)
            v10_v  = e(t_t, "v10",     i, j)
            wmag_v = e(t_t, "wind_mag",i, j)
            vpd_v  = e(t_t, "vpd",     i, j)
            feat[fi] = u10_v  * float(m_tm1[i, j]); fi += 1
            feat[fi] = v10_v  * float(m_tm1[i, j]); fi += 1
            feat[fi] = wmag_v * nbr_sum_t;           fi += 1
            feat[fi] = vpd_v  * nbr_sum_t;           fi += 1

            # I. Position
            feat[fi] = float(lat_norm[i]); fi += 1
            feat[fi] = float(lon_norm[j]); fi += 1

            # J. Season
            feat[fi] = season_val; fi += 1

            assert fi == n_feat, f"Feature count mismatch: {fi} vs {n_feat}"

            # TARGET
            targets = np.zeros(8, dtype=np.uint8)
            for k_d, d in enumerate(DIR_ORDER):
                di, dj = DIRS[d]
                ni, nj = i+di, j+dj
                targets[k_d] = int(new_at_tp1[ni, nj])

            X_list.append(feat)
            y_list.append(targets)
            meta_list.append((k, i, j))

        if (trip_i + 1) % 50 == 0 or trip_i == len(triplets) - 1:
            log.info(f"  Processed {trip_i+1}/{len(triplets)} triplets  "
                     f"samples so far: {len(X_list):,}")

    X    = np.array(X_list,  dtype=np.float32)
    y    = np.array(y_list,  dtype=np.uint8)
    meta = np.array(meta_list, dtype=np.int32)
    return X, y, meta, feat_names


def main():
    era5     = np.load(os.path.join(OUT_DIR, "era5_aligned.npy"))
    mask     = np.load(os.path.join(OUT_DIR, "mask_aligned.npy"))
    ts       = np.load(os.path.join(OUT_DIR, "ts_aligned.npy"))
    trips    = np.load(os.path.join(OUT_DIR, "valid_triplets.npy"))
    sprd     = np.load(os.path.join(OUT_DIR, "triplet_spread.npy"))
    sf       = np.load(os.path.join(OUT_DIR, "season_aligned.npy"))
    era5_vn  = np.load(os.path.join(OUT_DIR, "era5_varnames.npy"), allow_pickle=True)
    g        = np.load(os.path.join(OUT_DIR, "grid.npz"))
    lats, lons = g["lats"], g["lons"]

    log.info(f"Mask: {mask.shape}  ERA5: {era5.shape}")
    log.info(f"Triplets: {len(trips)}  ERA5 vars: {list(era5_vn)}")

    X, y, meta, feat_names = build_features(
        mask, era5, era5_vn, trips, sprd, lats, lons, sf
    )

    log.info(f"\nDataset:")
    log.info(f"  Samples    : {len(X):,}")
    log.info(f"  Features   : {X.shape[1]}")
    log.info(f"  Memory     : {X.nbytes/1e6:.1f} MB (X) + {y.nbytes/1e6:.1f} MB (y)")

    log.info("\nClass balance per direction:")
    for k, d in enumerate(DIR_ORDER):
        pos  = int(y[:,k].sum())
        rate = 100.0 * pos / len(y)
        log.info(f"  {d:3s}: {pos:6,}/{len(y):,} = {rate:.1f}%")

    any_spread = int((y.sum(axis=1) > 0).sum())
    log.info(f"\nSamples with ≥1 spread: {any_spread:,}/{len(y):,} = "
             f"{100*any_spread/len(y):.1f}%")

    # Season balance
    for flag, name in [(0,"APR_MAY"),(1,"OCT_NOV")]:
        idx = np.where(sf[meta[:,0]] == flag)[0]
        if len(idx):
            pos = int(y[idx].sum())
            log.info(f"  {name}: {len(idx):,} samples, {pos:,} positive labels")

    np.save(os.path.join(OUT_DIR, "X.npy"),            X)
    np.save(os.path.join(OUT_DIR, "y.npy"),            y)
    np.save(os.path.join(OUT_DIR, "feature_names.npy"),np.array(feat_names))
    np.save(os.path.join(OUT_DIR, "sample_meta.npy"),  meta)
    log.info(f"\nSaved → X{X.shape}  y{y.shape}")
    log.info("Step 4 complete ✓")


if __name__ == "__main__":
    main()



