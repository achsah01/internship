
"""
fira_wind_inference.py 
================================================================================

"""

import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
import geopandas as gpd
from scipy.ndimage import gaussian_filter
from scipy.stats import circmean, circstd

# ── Paths ──────────────────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.abspath(__file__))
OUT   = "/home/guest/Documents/fira-2models-xgb/outputs"
FIGS  = os.path.join(OUT, "figures", "wind")
MDL_DIR = os.path.join(OUT, "models_oct_nov")
SHP_R = os.path.join(BASE, "shapefiles", "focus_states.geojson")
SHP_P = os.path.join(BASE, "shapefiles", "punjab_haryana.geojson")
os.makedirs(FIGS, exist_ok=True)

# ── Direction definitions ──────────────────────────────────────────────────
DIR_ORDER = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIRS = {
    "N":  (+1,  0), "NE": (+1, +1), "E":  ( 0, +1), "SE": (-1, +1),
    "S":  (-1,  0), "SW": (-1, -1), "W":  ( 0, -1), "NW": (+1, -1),
}
DIR_UNIT_UV = np.array([
    [ 0.0000,  1.0000],   # N
    [ 0.7071,  0.7071],   # NE
    [ 1.0000,  0.0000],   # E
    [ 0.7071, -0.7071],   # SE
    [ 0.0000, -1.0000],   # S
    [-0.7071, -0.7071],   # SW
    [-1.0000,  0.0000],   # W
    [-0.7071,  0.7071],   # NW
], dtype=np.float32)

# ── Light-mode palette ─────────────────────────────────────────────────────
WHITE   = "#FFFFFF"
AX_BG   = "#EEF3FA"
BORD    = "#94A3B8"
TXT_BLK = "#000000"
TXT2    = "#1E293B"
C_FIRE  = "#DC2626"
C_SPRD  = "#16A34A"
C_PRED  = "#EA580C"
C_TP    = "#16A34A"
C_FP    = "#F59E0B"
C_FN    = "#DC2626"
C_WIND  = "#1E40AF"
C_INF   = "#7C3AED"


# ════════════════════════════════════════════════════════════════════════════
# Real model inference  (ported from visualize_fira.py — NO leakage)
# ════════════════════════════════════════════════════════════════════════════

def _probe_scaler_width():
    sc_path = os.path.join(MDL_DIR, "scaler_oct_nov.joblib")
    if not os.path.exists(sc_path):
        return None, None
    try:
        import joblib
        sc = joblib.load(sc_path)
        return sc, int(sc.n_features_in_)
    except Exception as e:
        print(f"  [Scaler] Load error: {e}")
        return None, None


def _probe_base_width():
    RICH_EXTRA = 62
    rich_path = os.path.join(MDL_DIR, "feature_names_rich.npy")
    base_path = os.path.join(OUT, "feature_names.npy")

    if os.path.exists(rich_path):
        rich_names = np.load(rich_path, allow_pickle=True)
        base_used  = len(rich_names) - RICH_EXTRA
        print(f"  [Features] rich_names={len(rich_names)}  "
              f"rich_extra={RICH_EXTRA}  base_used={base_used}")
        return base_used

    if os.path.exists(base_path):
        base_names = np.load(base_path, allow_pickle=True)
        print(f"  [Features] base from feature_names.npy = {len(base_names)}")
        return len(base_names)

    x_path = os.path.join(OUT, "X.npy")
    if os.path.exists(x_path):
        n = np.load(x_path, mmap_mode="r").shape[1]
        print(f"  [Features] Inferred base width from X.npy: {n}")
        return n

    return None


def _build_rich_block(k, mask, era5, era5_vn, meta_arr, n_lat, n_lon):
    era5_list = list(era5_vn)

    def _idx(name):
        return era5_list.index(name) if name in era5_list else None

    u_idx     = _idx("u10")
    v_idx     = _idx("v10")
    rh_idx    = _idx("rh")
    vpd_idx   = _idx("vpd")
    swvl1_idx = _idx("swvl1")

    trip_rows = np.where(meta_arr[:, 0] == k)[0]
    if len(trip_rows) == 0:
        return None, None

    rows_ij    = meta_arr[trip_rows, 1:3]
    extra_list = []

    for s_i in range(len(trip_rows)):
        ts_k = int(meta_arr[trip_rows[s_i], 0])
        row  = int(rows_ij[s_i, 0])
        col  = int(rows_ij[s_i, 1])
        f    = []

        # 3×3 neighbourhood at T and T-1  (9 + 9 = 18)
        for lag in [0, -1]:
            t_k = ts_k + lag
            m   = mask[t_k] if 0 <= t_k < len(mask) else np.zeros((n_lat, n_lon), np.uint8)
            r0, r1 = max(0, row-1), min(n_lat, row+2)
            c0, c1 = max(0, col-1), min(n_lon, col+2)
            patch  = m[r0:r1, c0:c1].astype(np.float32)
            pad    = np.zeros(9, np.float32)
            pad[:patch.size] = patch.ravel()
            f.extend(pad.tolist())

        # 5×5 fire density  (1)
        r0_5, r1_5 = max(0, row-2), min(n_lat, row+3)
        c0_5, c1_5 = max(0, col-2), min(n_lon, col+3)
        big = mask[ts_k][r0_5:r1_5, c0_5:c1_5].astype(float)
        f.append(float(big.sum() / max(big.size, 1)))

        # Wind alignment per direction  (8)
        if u_idx is not None and v_idx is not None:
            u = float(era5[ts_k, u_idx, row, col])
            v = float(era5[ts_k, v_idx, row, col])
            for dname in DIR_ORDER:
                di, dj = DIRS[dname]
                d_len  = max((di**2 + dj**2)**0.5, 1e-6)
                f.append(float((u*dj + v*di) / d_len))
        else:
            f.extend([0.0]*8)

        # Neighbour ERA5 per direction  (8 × 4 = 32)
        for dname in DIR_ORDER:
            di, dj = DIRS[dname]
            ni, nj = row+di, col+dj
            if 0 <= ni < n_lat and 0 <= nj < n_lon:
                for iv in [u_idx, v_idx, vpd_idx, rh_idx]:
                    f.append(float(era5[ts_k, iv, ni, nj]) if iv is not None else 0.0)
            else:
                f.extend([0.0]*4)

        # Soil moisture  (1)
        f.append(float(era5[ts_k, swvl1_idx, row, col]) if swvl1_idx is not None else 0.0)

        # Log cluster size  (1)
        f.append(float(np.log1p(mask[ts_k].sum())))

        # Perimeter score  (1)
        perim = sum(
            1 for di in [-1, 0, 1] for dj in [-1, 0, 1]
            if not (di == 0 and dj == 0)
            and 0 <= row+di < n_lat and 0 <= col+dj < n_lon
            and mask[ts_k][row+di, col+dj] == 0
        )
        f.append(perim / 8.0)

        assert len(f) == 62, f"Rich block width wrong: {len(f)} (expected 62)"
        extra_list.append(f)

    return np.array(extra_list, np.float32), rows_ij.astype(np.int32)


def try_load_models():
    try:
        import joblib
        thresh  = np.load(os.path.join(MDL_DIR, "thresholds_oct_nov.npy"))
        models  = {}
        for ki, d in enumerate(DIR_ORDER):
            p = os.path.join(MDL_DIR, f"xgb_{d}.joblib")
            if os.path.exists(p):
                models[d] = (joblib.load(p), float(thresh[ki]))
        if models:
            print(f"  [Models] Loaded {len(models)}/8 directional models")
        return models if models else None
    except Exception as e:
        print(f"  [Models] Load error: {e}")
        return None


def run_real_inference(mask, era5, era5_vn, k):
    """
    Run real XGBoost inference for triplet k.
    Returns
    -------
    pred_spread : [n_lat, n_lon] float32  — ALL predicted pixels (TP + FP)
    dir_probs   : [N_fire, 8]  float32   — raw probabilities per direction
    rows_ij     : [N_fire, 2]  int32     — fire cell grid indices
    models_ok   : bool
    """
    n_lat, n_lon = mask.shape[1], mask.shape[2]
    pred_spread  = np.zeros((n_lat, n_lon), np.float32)
    models       = try_load_models()

    if models is None:
        print("  [Inference] No models found — falling back to ground truth simulation")
        return None, None, None, False

    try:
        import joblib

        scaler, scaler_n = _probe_scaler_width()
        if scaler is None:
            raise RuntimeError("Scaler not found")

        base_n = _probe_base_width()
        if base_n is None:
            raise RuntimeError("Cannot determine base feature width")

        X_base_all = np.load(os.path.join(OUT, "X.npy"))
        meta_all   = np.load(os.path.join(OUT, "sample_meta.npy"))

        X_base_all_sliced = X_base_all[:, :base_n]

        rich_block, rows_ij = _build_rich_block(
            k, mask, era5, era5_vn, meta_all, n_lat, n_lon
        )

        if rich_block is None:
            raise RuntimeError(f"No saved samples for triplet k={k}")

        trip_rows   = np.where(meta_all[:, 0] == k)[0]
        X_base_trip = X_base_all_sliced[trip_rows]
        X_rich      = np.hstack([X_base_trip, rich_block]).astype(np.float32)
        actual_n    = X_rich.shape[1]
        print(f"  [Inference] X_rich: {actual_n} features "
              f"(base={base_n}+rich=62)  |  scaler expects {scaler_n}")

        # Robust dimension alignment
        if actual_n != scaler_n:
            diff = scaler_n - actual_n
            if diff > 0:
                print(f"  [Inference] Padding {diff} zero columns")
                X_rich = np.hstack([X_rich, np.zeros((len(X_rich), diff), np.float32)])
            else:
                print(f"  [Inference] Trimming {-diff} columns")
                X_rich = X_rich[:, :scaler_n]

        X_sc = scaler.transform(X_rich)

        # dir_probs: raw probabilities [N_fire, 8]
        dir_probs = np.zeros((len(rows_ij), 8), np.float32)
        for dk, dname in enumerate(DIR_ORDER):
            if dname not in models:
                continue
            mdl, thr = models[dname]
            probs = mdl.predict_proba(X_sc)[:, 1]
            dir_probs[:, dk] = probs.astype(np.float32)

            # Build pred_spread from threshold (ALL predicted cells, including FP)
            predicted = (probs >= thr)
            for s_i, (row, col) in enumerate(rows_ij):
                if predicted[s_i]:
                    di, dj = DIRS[dname]
                    ni, nj = int(row)+di, int(col)+dj
                    if 0 <= ni < n_lat and 0 <= nj < n_lon:
                        pred_spread[ni, nj] = 1.0

        tp_px = int(((pred_spread == 1) & (((mask[k+1]==1)&(mask[k]==0)) == 1)).sum())
        fp_px = int(((pred_spread == 1) & (((mask[k+1]==1)&(mask[k]==0)) == 0)).sum())
        fn_px = int(((pred_spread == 0) & (((mask[k+1]==1)&(mask[k]==0)) == 1)).sum())
        prec  = tp_px / max(tp_px+fp_px, 1)
        rec   = tp_px / max(tp_px+fn_px, 1)
        f1    = 2*prec*rec / max(prec+rec, 1e-6)
        print(f"  [Inference] pred={int(pred_spread.sum())} px  "
              f"TP={tp_px} FP={fp_px} FN={fn_px}  "
              f"P={prec:.2f} R={rec:.2f} F1={f1:.2f}")

        return pred_spread, dir_probs, rows_ij, True

    except Exception as e:
        print(f"  [Inference] Failed: {e}")
        import traceback; traceback.print_exc()
        return None, None, None, False


def simulate_dir_probs_from_ground_truth(mask, k, rows_ij, noise=0.08, seed=42):
    """
    Fallback only — used when real models unavailable.
    NOTE: This causes leakage (uses mask[k+1]). Real inference is always preferred.
    """
    print("  [WARNING] Using simulated dir_probs — NOT real model output (leakage present)")
    rng   = np.random.default_rng(seed)
    n_lat = mask.shape[1]; n_lon = mask.shape[2]
    m_t   = mask[k]; m_tp1 = mask[k+1]
    n_fire = len(rows_ij)
    probs  = np.zeros((n_fire, 8), np.float32)

    dir_vec_arr = [(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]
    for si, (ri, ci) in enumerate(rows_ij):
        for di, (dr, dc) in enumerate(dir_vec_arr):
            ni, nj = ri+dr, ci+dc
            if 0 <= ni < n_lat and 0 <= nj < n_lon:
                true_spread = int(m_tp1[ni, nj] == 1 and m_t[ni, nj] == 0)
            else:
                true_spread = 0
            if true_spread:
                probs[si, di] = np.clip(0.70 + rng.normal(0, noise), 0.05, 0.99)
            else:
                probs[si, di] = np.clip(0.08 + rng.normal(0, noise*0.5), 0.01, 0.40)
    return probs


# ════════════════════════════════════════════════════════════════════════════
# 1-2.  Core: directional probabilities → inferred wind vector
# ════════════════════════════════════════════════════════════════════════════

def compute_inferred_wind_field(dir_probs, rows_ij, n_lat, n_lon):
    """
    Convert per-pixel 8-directional spread probabilities into an inferred
    wind (u, v) field on the fire grid.

    Parameters
    ----------
    dir_probs : float32 [N_fire, 8]
    rows_ij   : int32   [N_fire, 2]
    n_lat, n_lon : int

    Returns dict with u_inf, v_inf, mag_inf, dir_inf (grids) +
                      u_raw, v_raw, dir_raw, mag_raw (per-pixel arrays)
    """
    uv_raw = dir_probs @ DIR_UNIT_UV          # [N_fire, 2]
    u_raw  = uv_raw[:, 0].astype(np.float32)
    v_raw  = uv_raw[:, 1].astype(np.float32)
    mag_raw = np.sqrt(u_raw**2 + v_raw**2)
    dir_raw = (np.degrees(np.arctan2(u_raw, v_raw)) % 360).astype(np.float32)

    u_inf   = np.full((n_lat, n_lon), np.nan, np.float32)
    v_inf   = np.full((n_lat, n_lon), np.nan, np.float32)
    mag_inf = np.full((n_lat, n_lon), np.nan, np.float32)
    dir_inf = np.full((n_lat, n_lon), np.nan, np.float32)

    rows = rows_ij[:, 0].astype(int)
    cols = rows_ij[:, 1].astype(int)
    u_inf  [rows, cols] = u_raw
    v_inf  [rows, cols] = v_raw
    mag_inf[rows, cols] = mag_raw
    dir_inf[rows, cols] = dir_raw

    return dict(u_inf=u_inf, v_inf=v_inf, mag_inf=mag_inf, dir_inf=dir_inf,
                u_raw=u_raw, v_raw=v_raw, dir_raw=dir_raw, mag_raw=mag_raw)


# ════════════════════════════════════════════════════════════════════════════
# 4.  ERA5 wind extraction
# ════════════════════════════════════════════════════════════════════════════

def extract_era5_wind(era5, era5_vn, t):
    u10  = era5[t, list(era5_vn).index("u10")].astype(np.float32)
    v10  = era5[t, list(era5_vn).index("v10")].astype(np.float32)
    wmag = np.sqrt(u10**2 + v10**2).astype(np.float32)
    wdir = (np.degrees(np.arctan2(u10, v10)) % 360).astype(np.float32)
    return u10, v10, wmag, wdir


# ════════════════════════════════════════════════════════════════════════════
# 6-7.  Angular error + circular statistics
# ════════════════════════════════════════════════════════════════════════════

def angular_diff(a_deg, b_deg):
    diff = a_deg - b_deg
    return ((diff + 180.0) % 360.0) - 180.0


def compute_angular_error(dir_inf, wdir_era5, fire_mask):
    """Angular error between inferred spread direction and ERA5 wind direction."""
    valid   = (fire_mask == 1) & np.isfinite(dir_inf) & np.isfinite(wdir_era5)
    err_map = np.where(valid, angular_diff(dir_inf, wdir_era5), np.nan)
    abs_map = np.where(valid, np.abs(err_map), np.nan)
    err_vals = err_map[valid].astype(float)
    abs_vals = abs_map[valid].astype(float)
    n_pix    = int(valid.sum())

    if n_pix == 0:
        return dict(error_map=err_map, abs_error=abs_map,
                    mean_ae=np.nan, median_ae=np.nan,
                    circ_corr=np.nan, n_pixels=0,
                    pct_within_45=np.nan, pct_within_90=np.nan)

    mean_ae   = float(np.mean(abs_vals))
    median_ae = float(np.median(abs_vals))
    pct_45    = float(100.0 * (abs_vals <= 45).sum() / n_pix)
    pct_90    = float(100.0 * (abs_vals <= 90).sum() / n_pix)

    alpha   = np.deg2rad(dir_inf[valid])
    beta    = np.deg2rad(wdir_era5[valid])
    alpha_m = circmean(alpha, high=2*np.pi, low=0)
    beta_m  = circmean(beta,  high=2*np.pi, low=0)
    sa = np.sin(alpha - alpha_m)
    sb = np.sin(beta  - beta_m)
    num = float(np.sum(sa * sb))
    den = float(np.sqrt(np.sum(sa**2) * np.sum(sb**2)))
    circ_corr = num / (den + 1e-12)

    return dict(error_map=err_map, abs_error=abs_map,
                mean_ae=mean_ae, median_ae=median_ae,
                circ_corr=circ_corr, n_pixels=n_pix,
                pct_within_45=pct_45, pct_within_90=pct_90)


# ════════════════════════════════════════════════════════════════════════════
# Shared axis styling helpers
# ════════════════════════════════════════════════════════════════════════════

def _map_ax_style(ax, lats, lons, region, ph,
                  title="", xlabel=True, ylabel=True, title_size=11):
    ax.set_facecolor(AX_BG)
    ax.set_xlim(lons[0] - 0.06, lons[-1] + 0.06)
    ax.set_ylim(lats[0] - 0.06, lats[-1] + 0.06)
    ax.set_xticks(np.arange(74, 79, 1))
    ax.set_yticks(np.arange(27, 34, 1))
    ax.tick_params(labelsize=9, colors=TXT_BLK, length=4, width=1.0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold"); label.set_color(TXT_BLK)
    ax.spines[:].set_color(BORD); ax.spines[:].set_linewidth(1.0)
    ax.grid(True, color="#D1DCF0", linewidth=0.55, zorder=0)
    if xlabel:
        ax.set_xlabel("Longitude (°E)", fontsize=10, color=TXT_BLK,
                      fontweight="bold", labelpad=4)
    if ylabel:
        ax.set_ylabel("Latitude (°N)", fontsize=10, color=TXT_BLK,
                      fontweight="bold", labelpad=4)
    if title:
        ax.set_title(title, fontsize=title_size, color=TXT_BLK,
                     fontweight="bold", pad=7)
    if region is not None:
        region.boundary.plot(ax=ax, color="#94A3B8", linewidth=0.9, zorder=5)
    if ph is not None:
        ph.boundary.plot(ax=ax, color="#0F172A", linewidth=2.2, zorder=6)
        for _, row in ph.iterrows():
            cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
            ax.text(cx, cy, row["NAME_1"],
                    ha="center", va="center", fontsize=9.5,
                    color=WHITE, fontweight="bold", zorder=7,
                    path_effects=[pe.withStroke(linewidth=3.0,
                                                foreground="#0F172A")])


def _badge(ax, text, loc="tr", size=8):
    x, y = (0.97, 0.96) if loc == "tr" else (0.03, 0.96)
    ha   = "right" if loc == "tr" else "left"
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="top",
            fontsize=size, color=TXT_BLK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=WHITE,
                      edgecolor=BORD, alpha=0.93, lw=0.9))


def _watermark(fig):
    fig.text(0.995, 0.003,
             "FIRA v3  |  Wind Inference from Directional Spread Probabilities  "
             "|  Real XGBoost predictions (no leakage)",
             ha="right", va="bottom", fontsize=6.5, color="#94A3B8")


def _cmap2(c):
    return LinearSegmentedColormap.from_list("", [WHITE, c], 2)


def _img(ext):
    return dict(origin="lower", extent=ext,
                interpolation="nearest", aspect="auto", zorder=2)


# ════════════════════════════════════════════════════════════════════════════
# W1. Prediction overlay — light mode  (T−1 | T | T+1 GT | T+1 Pred | TP/FP/FN)
# ════════════════════════════════════════════════════════════════════════════

def plot_prediction_overlay_light(mask, pred_spread, k, ist,
                                  lats, lons, region=None, ph=None,
                                  out_path=None, models_ok=True):
    m_tm1 = mask[k-1].astype(float)
    m_t   = mask[k  ].astype(float)
    m_tp1 = mask[k+1].astype(float)
    gt    = ((m_tp1 == 1) & (m_t == 0)).astype(float)
    tp    = ((pred_spread == 1) & (gt == 1)).astype(float)
    fp    = ((pred_spread == 1) & (gt == 0)).astype(float)
    fn    = ((pred_spread == 0) & (gt == 1)).astype(float)
    tpn   = int(tp.sum()); fpn = int(fp.sum()); fnn = int(fn.sum())
    prec  = tpn / max(tpn + fpn, 1)
    rec   = tpn / max(tpn + fnn, 1)
    f1    = 2 * prec * rec / max(prec + rec, 1e-9)

    ext = [lons[0], lons[-1], lats[0], lats[-1]]
    lbl = [str(ist[k-1])[:16], str(ist[k])[:16], str(ist[k+1])[:16]]

    fig = plt.figure(figsize=(24, 6.5), facecolor=WHITE)
    mode_tag = "Real XGBoost" if models_ok else "⚠ Simulated (leakage)"
    fig.suptitle(
        f"FIRA v3  —  Prediction Overlay [{mode_tag}]  |  T: {lbl[1]}  |  "
        f"{int(gt.sum())} ground truth spread pixels",
        fontsize=13, color=TXT_BLK, fontweight="bold", y=1.02)

    gs = gridspec.GridSpec(1, 5, figure=fig,
                           left=0.03, right=0.98, top=0.90, bottom=0.14,
                           wspace=0.14)

    panel_data = [
        (m_tm1,      _cmap2(C_FIRE), f"T−1  Fire State\n{lbl[0]}",
         f"{int(m_tm1.sum())} cells"),
        (m_t,        _cmap2(C_FIRE), f"T  Fire State\n{lbl[1]}",
         f"{int(m_t.sum())} cells"),
        (gt,         _cmap2(C_SPRD), f"T+1  Ground Truth Spread\n{lbl[2]}",
         f"{int(gt.sum())} new cells"),
        (pred_spread, _cmap2(C_PRED), f"T+1  Model Prediction",
         f"{int(pred_spread.sum())} predicted"),
        (None, None, f"Error Map  TP / FP / FN",
         f"F1={f1:.2f}  P={prec:.2f}  R={rec:.2f}"),
    ]

    axes = [fig.add_subplot(gs[ci]) for ci in range(5)]

    for ci, (ax, (data, cmap_p, ttl, badge_txt)) in enumerate(
            zip(axes, panel_data)):
        _map_ax_style(ax, lats, lons, region, ph, title=ttl,
                      xlabel=True, ylabel=(ci == 0), title_size=9.5)

        if data is not None and cmap_p is not None:
            ax.imshow(data, cmap=cmap_p, vmin=0, vmax=1, **_img(ext))
        else:
            h, w = gt.shape
            rgb  = np.ones((h, w, 3), float)
            rgb[tp == 1] = [0.086, 0.639, 0.259]
            rgb[fp == 1] = [0.957, 0.620, 0.043]
            rgb[fn == 1] = [0.863, 0.149, 0.149]
            ax.imshow(rgb, **_img(ext))
            ax.text(0.5, -0.14, f"TP = {tpn}   FP = {fpn}   FN = {fnn}",
                    transform=ax.transAxes, ha="center",
                    fontsize=9, color=TXT_BLK, fontweight="bold")

        _badge(ax, badge_txt)

    handles = [
        mpatches.Patch(color=C_FIRE, label="Active fire"),
        mpatches.Patch(color=C_SPRD, label="Ground truth new spread"),
        mpatches.Patch(color=C_PRED, label="Predicted spread"),
        mpatches.Patch(color=C_TP,   label="True Positive"),
        mpatches.Patch(color=C_FP,   label="False Positive"),
        mpatches.Patch(color=C_FN,   label="False Negative"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               fontsize=9.5, frameon=True, facecolor=WHITE, edgecolor=BORD,
               bbox_to_anchor=(0.5, -0.01))
    _watermark(fig)

    if out_path:
        fig.savefig(out_path, dpi=165, bbox_inches="tight",
                    facecolor=WHITE, edgecolor="none")
        print(f"  ✓  {os.path.basename(out_path):<55} "
              f"{os.path.getsize(out_path)//1024:>5} KB")
    return fig


# ════════════════════════════════════════════════════════════════════════════
# W2.  3-panel wind inference figure  (FIXED)
#
#  Panel 1 — TP/FP/FN error map  (exact same RGB logic as visualize_fira)
#             Wind inference arrows overlaid on fire pixels (PREDICTED cells)
#  Panel 2 — Inferred wind field from spread probabilities (quiver)
#  Panel 3 — Actual ERA5 wind field (quiver) + predicted spread overlay
#
#  Wind inference runs over fire SOURCE pixels (mask[k]==1), same as training.
#  pred_spread is ALL predicted cells — FP pixels ARE included.
# ════════════════════════════════════════════════════════════════════════════

def plot_wind_inference_3panel(
    mask:         np.ndarray,
    pred_spread:  np.ndarray,
    wind_inf:     dict,
    u10:          np.ndarray,
    v10:          np.ndarray,
    wmag_era5:    np.ndarray,
    wdir_era5:    np.ndarray,
    ang_err:      dict,
    k:            int,
    lats:         np.ndarray,
    lons:         np.ndarray,
    ist_label:    str,
    region=None,  ph=None,
    quiver_step:  int = 6,
    out_path:     str = None,
    models_ok:    bool = True,
) -> plt.Figure:
    """
    3-panel figure.
    Panel 1: TP/FP/FN error map with inferred wind arrows overlaid.
    Panel 2: Inferred wind from spread probabilities (quiver, purple).
    Panel 3: Actual ERA5 wind (quiver, blue) + predicted spread overlay.
    """
    ext   = [lons[0], lons[-1], lats[0], lats[-1]]
    n_lat = len(lats); n_lon = len(lons)

    # Compute TP/FP/FN from REAL prediction vs ground truth
    m_t   = mask[k  ]
    m_tp1 = mask[k+1]
    gt    = ((m_tp1 == 1) & (m_t == 0)).astype(np.float32)
    tp    = ((pred_spread == 1) & (gt == 1)).astype(np.float32)
    fp    = ((pred_spread == 1) & (gt == 0)).astype(np.float32)
    fn    = ((pred_spread == 0) & (gt == 1)).astype(np.float32)
    tpn   = int(tp.sum()); fpn = int(fp.sum()); fnn = int(fn.sum())
    prec  = tpn / max(tpn + fpn, 1)
    rec   = tpn / max(tpn + fnn, 1)
    f1    = 2 * prec * rec / max(prec + rec, 1e-9)

    mode_tag = "Real XGBoost (no leakage)" if models_ok else "⚠ Simulated (leakage)"

    fig = plt.figure(figsize=(22, 8.5), facecolor=WHITE)
    fig.suptitle(
        f"Effective Wind Inference from Directional Spread Probabilities  "
        f"|  T: {ist_label}  [{mode_tag}]\n"
        "Panel 1: TP/FP/FN error + inferred wind arrows  ·  "
        "Panel 2: Wind inferred from model (purple)  ·  Panel 3: Actual ERA5 wind (blue)",
        fontsize=11.5, color=TXT_BLK, fontweight="bold", y=1.01)

    gs = gridspec.GridSpec(1, 3, figure=fig,
                           left=0.04, right=0.97, top=0.92, bottom=0.13,
                           wspace=0.18)

    # ── Panel 1: TP/FP/FN map + inferred wind arrows ──────────────────────
    ax1 = fig.add_subplot(gs[0])
    _map_ax_style(ax1, lats, lons, region, ph,
                  title=f"Predicted Spread Error Map\n"
                        f"TP={tpn}  FP={fpn}  FN={fnn}  "
                        f"F1={f1:.2f}  P={prec:.2f}  R={rec:.2f}",
                  xlabel=True, ylabel=True, title_size=9.5)

    # RGB error map — same logic as visualize_fira.py
    h, w  = gt.shape
    rgb   = np.ones((h, w, 3), float)         # white background
    rgb[tp == 1] = [0.086, 0.639, 0.259]      # TP green
    rgb[fp == 1] = [0.957, 0.620, 0.043]      # FP amber
    rgb[fn == 1] = [0.863, 0.149, 0.149]      # FN red
    ax1.imshow(rgb, **_img(ext))

    # Inferred wind arrows overlaid on fire source pixels (mask[k]==1)
    u_inf    = wind_inf["u_inf"]
    v_inf    = wind_inf["v_inf"]
    mag_inf  = wind_inf["mag_inf"]
    fire_rows, fire_cols = np.where(np.isfinite(u_inf))
    sub = np.arange(0, len(fire_rows), quiver_step)
    fr_s = fire_rows[sub]; fc_s = fire_cols[sub]
    ui   = u_inf[fr_s, fc_s]; vi = v_inf[fr_s, fc_s]
    mi   = np.sqrt(ui**2 + vi**2)
    scale_len = np.clip(mi / (np.nanpercentile(mag_inf, 80) + 1e-6), 0.3, 1.0)
    ui_n = ui / np.clip(mi, 0.01, None) * scale_len
    vi_n = vi / np.clip(mi, 0.01, None) * scale_len

    ax1.quiver(lons[fc_s], lats[fr_s], ui_n, vi_n,
               color=C_INF, scale=28, width=0.0032, alpha=0.85, zorder=6,
               pivot="mid", headlength=4, headwidth=3.5)

    _badge(ax1, f"n={len(sub)} inferred wind arrows", size=7.5)
    ax1.text(0.5, -0.12,
             "Green=TP  Amber=FP  Red=FN  |  Purple arrows = inferred wind\n"
             "Arrows on fire SOURCE cells (mask[T]=1), pred_spread includes ALL TP+FP",
             transform=ax1.transAxes, ha="center", fontsize=8, color=TXT2, style="italic")

    # ── Panel 2: inferred wind field (quiver + magnitude background) ───────
    ax2 = fig.add_subplot(gs[1])
    _map_ax_style(ax2, lats, lons, region, ph,
                  title="Inferred Wind from Spread Probabilities\n"
                        "(resultant of 8-direction prob-weighted unit vectors)",
                  xlabel=True, ylabel=False, title_size=10)

    mag_plot = np.where(np.isfinite(mag_inf), mag_inf, 0.0)
    im2 = ax2.imshow(mag_plot, origin="lower", extent=ext,
                     cmap="Purples", vmin=0,
                     vmax=np.nanpercentile(mag_inf, 95) if np.any(np.isfinite(mag_inf)) else 1,
                     interpolation="bilinear", aspect="auto",
                     zorder=2, alpha=0.65)
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.028, pad=0.01, shrink=0.82)
    cbar2.set_label("Inferred resultant magnitude\n(prob-weighted)", fontsize=8,
                    color=TXT_BLK, fontweight="bold")
    cbar2.ax.tick_params(labelsize=8, colors=TXT_BLK)
    cbar2.outline.set_edgecolor(BORD)

    ax2.quiver(lons[fc_s], lats[fr_s], ui_n, vi_n,
               mi, cmap="Purples", clim=(0, np.nanpercentile(mi, 95) if len(mi) else 1),
               scale=28, width=0.0032, alpha=0.90, zorder=5,
               pivot="mid", headlength=4, headwidth=3.5)

    _badge(ax2, f"n = {len(sub)} arrows  (step={quiver_step})")
    ax2.text(0.5, -0.12,
             "Arrow direction = resultant spread direction  ·  Colour = magnitude\n"
             "Based on REAL model dir_probs (no ground truth leakage)",
             transform=ax2.transAxes, ha="center", fontsize=8.5,
             color=TXT2, style="italic")

    # ── Panel 3: ERA5 actual wind + predicted spread overlay ───────────────
    ax3 = fig.add_subplot(gs[2])
    _map_ax_style(ax3, lats, lons, region, ph,
                  title="Actual ERA5 10 m Wind\n"
                        "(physical wind that drove fire behaviour)",
                  xlabel=True, ylabel=False, title_size=10)

    im3 = ax3.imshow(wmag_era5, origin="lower", extent=ext,
                     cmap="Blues", vmin=0, vmax=wmag_era5.max(),
                     interpolation="bilinear", aspect="auto",
                     zorder=2, alpha=0.60)
    cbar3 = plt.colorbar(im3, ax=ax3, fraction=0.028, pad=0.01, shrink=0.82)
    cbar3.set_label("ERA5 wind speed (m s⁻¹)", fontsize=8,
                    color=TXT_BLK, fontweight="bold")
    cbar3.ax.tick_params(labelsize=8, colors=TXT_BLK)
    cbar3.outline.set_edgecolor(BORD)

    step_era = 8
    I  = np.arange(0, n_lat, step_era)
    J  = np.arange(0, n_lon, step_era)
    JJ, II = np.meshgrid(J, I)
    ue = u10[II, JJ]; ve = v10[II, JJ]
    me = np.sqrt(ue**2 + ve**2)
    ue_n = ue / np.clip(me, 0.1, None)
    ve_n = ve / np.clip(me, 0.1, None)
    ax3.quiver(lons[JJ], lats[II], ue_n, ve_n,
               me, cmap="Blues", clim=(0, wmag_era5.max()),
               scale=28, width=0.0030, alpha=0.90, zorder=5,
               pivot="mid", headlength=4, headwidth=3.5)

    # Overlay predicted spread (TP+FP) in orange — semi-transparent
    ax3.imshow(pred_spread, cmap=_cmap2(C_PRED), vmin=0, vmax=1,
               alpha=0.45, **_img(ext))
    # Overlay FN in red — these were missed
    fn_overlay = np.zeros_like(pred_spread)
    fn_overlay[fn == 1] = 1.0
    ax3.imshow(fn_overlay, cmap=_cmap2(C_FN), vmin=0, vmax=1,
               alpha=0.40, **_img(ext))

    # Stats box
    stats_txt = (
        f"Mean angular error: {ang_err['mean_ae']:.1f}°\n"
        f"Median angular error: {ang_err['median_ae']:.1f}°\n"
        f"Circular correlation: {ang_err['circ_corr']:.3f}\n"
        f"Within 45°: {ang_err['pct_within_45']:.1f}%\n"
        f"Within 90°: {ang_err['pct_within_90']:.1f}%\n"
        f"n = {ang_err['n_pixels']:,} fire pixels"
    )
    ax3.text(0.03, 0.03, stats_txt, transform=ax3.transAxes,
             fontsize=8, color=TXT_BLK, va="bottom", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.45", facecolor=WHITE,
                       edgecolor=BORD, alpha=0.95, lw=1.0))

    ax3.text(0.5, -0.12,
             "ERA5 u10, v10 at T  |  Orange = predicted spread (TP+FP)  |  Red = FN (missed)\n"
             "Colour = wind speed (m/s)  ·  Length normalised to direction",
             transform=ax3.transAxes, ha="center", fontsize=8.5,
             color=TXT2, style="italic")

    handles = [
        mpatches.Patch(color=C_TP,   label="True Positive (TP)"),
        mpatches.Patch(color=C_FP,   label="False Positive (FP)"),
        mpatches.Patch(color=C_FN,   label="False Negative (FN)"),
        plt.Line2D([0],[0], color=C_INF,  lw=2, marker=">",
                   label="Inferred wind (spread probs)"),
        plt.Line2D([0],[0], color=C_WIND, lw=2, marker=">",
                   label="ERA5 actual wind"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               fontsize=9.5, frameon=True, facecolor=WHITE, edgecolor=BORD,
               bbox_to_anchor=(0.5, 0.005))
    _watermark(fig)

    if out_path:
        fig.savefig(out_path, dpi=165, bbox_inches="tight",
                    facecolor=WHITE, edgecolor="none")
        print(f"  ✓  {os.path.basename(out_path):<55} "
              f"{os.path.getsize(out_path)//1024:>5} KB")
    return fig


# ════════════════════════════════════════════════════════════════════════════
# W3. Angular error map
# ════════════════════════════════════════════════════════════════════════════

def plot_angular_error_map(ang_err, lats, lons, ist_label,
                           region=None, ph=None, out_path=None):
    err_map = ang_err["error_map"]
    ext     = [lons[0], lons[-1], lats[0], lats[-1]]

    fig, ax = plt.subplots(figsize=(10, 8.5), facecolor=WHITE)
    _map_ax_style(ax, lats, lons, region, ph,
                  title=f"Pixel-wise Angular Error: Inferred − ERA5 Wind Direction\n"
                        f"T: {ist_label}  |  Mean |err| = {ang_err['mean_ae']:.1f}°  "
                        f"|  Circ. corr = {ang_err['circ_corr']:.3f}",
                  xlabel=True, ylabel=True, title_size=11)

    vmax = 90.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im   = ax.imshow(err_map, origin="lower", extent=ext,
                     cmap="RdBu_r", norm=norm,
                     interpolation="bilinear", aspect="auto", zorder=2)
    cbar = plt.colorbar(im, ax=ax, fraction=0.030, pad=0.01, shrink=0.88)
    cbar.set_label("Signed angular error (°)  [inferred − ERA5]",
                   fontsize=9.5, color=TXT_BLK, fontweight="bold")
    cbar.ax.tick_params(labelsize=9, colors=TXT_BLK)
    cbar.outline.set_edgecolor(BORD)
    cbar.set_ticks([-90, -45, 0, 45, 90])
    cbar.set_ticklabels(["-90°", "-45°", "0°\n(perfect)", "+45°", "+90°"])

    ax.axhline(lats.mean(), color="#64748B", lw=0.6, ls=":", zorder=4, alpha=0.5)
    ax.axvline(lons.mean(), color="#64748B", lw=0.6, ls=":", zorder=4, alpha=0.5)

    stats = (
        f"Mean |err|:   {ang_err['mean_ae']:.1f}°\n"
        f"Median |err|: {ang_err['median_ae']:.1f}°\n"
        f"Within ±45°:  {ang_err['pct_within_45']:.1f}%\n"
        f"Within ±90°:  {ang_err['pct_within_90']:.1f}%\n"
        f"Circ. corr:   {ang_err['circ_corr']:.3f}\n"
        f"n = {ang_err['n_pixels']:,} fire pixels"
    )
    ax.text(0.025, 0.025, stats, transform=ax.transAxes,
            fontsize=9, color=TXT_BLK, va="bottom", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=WHITE,
                      edgecolor=BORD, alpha=0.95, lw=1.0))
    _watermark(fig)

    if out_path:
        fig.savefig(out_path, dpi=165, bbox_inches="tight",
                    facecolor=WHITE, edgecolor="none")
        print(f"  ✓  {os.path.basename(out_path):<55} "
              f"{os.path.getsize(out_path)//1024:>5} KB")
    return fig


# ════════════════════════════════════════════════════════════════════════════
# W4. Wind stats summary
# ════════════════════════════════════════════════════════════════════════════

def plot_wind_stats_summary(wind_inf, wdir_era5, ang_err,
                            fire_mask, ist_label, out_path=None):
    valid     = (fire_mask == 1) & np.isfinite(wind_inf["dir_inf"])
    dir_inf_v = wind_inf["dir_inf"][valid]
    dir_era_v = wdir_era5[valid]
    mag_inf_v = wind_inf["mag_inf"][valid]
    abs_err_v = np.abs(ang_err["abs_error"][valid])

    fig = plt.figure(figsize=(20, 9), facecolor=WHITE)
    fig.suptitle(
        f"Wind Inference Statistics  |  T: {ist_label}\n"
        f"Comparing spread-inferred wind direction vs ERA5 actual wind  "
        f"[Real XGBoost predictions]",
        fontsize=13, color=TXT_BLK, fontweight="bold", y=1.01)

    gs = gridspec.GridSpec(1, 4, figure=fig,
                           left=0.05, right=0.97, top=0.90, bottom=0.13,
                           wspace=0.32)

    # (a) |Angular error| histogram
    ax_a = fig.add_subplot(gs[0])
    n_bins = 36
    counts, edges = np.histogram(abs_err_v, bins=n_bins, range=(0, 180))
    colors_h = plt.cm.RdYlGn_r(counts / (counts.max() + 1e-6))
    ax_a.bar(edges[:-1], counts, width=np.diff(edges),
             color=colors_h, edgecolor=WHITE, linewidth=0.4, align="edge")
    ax_a.axvline(ang_err["mean_ae"],   color="#DC2626", lw=2,
                 linestyle="--", label=f"Mean {ang_err['mean_ae']:.1f}°")
    ax_a.axvline(ang_err["median_ae"], color="#2563EB", lw=2,
                 linestyle=":",  label=f"Median {ang_err['median_ae']:.1f}°")
    ax_a.axvspan(0, 45, alpha=0.06, color="#16A34A", label="Within 45°")
    ax_a.axvspan(0, 90, alpha=0.04, color="#CA8A04")
    ax_a.set_xlabel("Absolute angular error (°)", fontsize=10, color=TXT_BLK, fontweight="bold")
    ax_a.set_ylabel("Fire pixel count",           fontsize=10, color=TXT_BLK, fontweight="bold")
    ax_a.set_title("Angular Error Distribution\n(0° = perfect alignment)",
                   fontsize=10, color=TXT_BLK, fontweight="bold", pad=6)
    ax_a.legend(fontsize=8.5, frameon=True, facecolor=WHITE, edgecolor=BORD)
    ax_a.set_facecolor(AX_BG)
    ax_a.spines[["top","right"]].set_visible(False)
    ax_a.spines[["left","bottom"]].set_color(BORD)
    ax_a.tick_params(colors=TXT_BLK, labelsize=9)
    ax_a.grid(axis="y", color="#E2E8F0", lw=0.6)
    ax_a.text(0.97, 0.97,
              f"{ang_err['pct_within_45']:.0f}% within 45°\n"
              f"{ang_err['pct_within_90']:.0f}% within 90°",
              transform=ax_a.transAxes, ha="right", va="top",
              fontsize=9, color=TXT_BLK, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.35", facecolor=WHITE,
                        edgecolor=BORD, alpha=0.9))

    # (b) Scatter: inferred vs ERA5 direction
    ax_b = fig.add_subplot(gs[1])
    subsample = max(1, len(dir_inf_v) // 2000)
    sc = ax_b.scatter(dir_era_v[::subsample], dir_inf_v[::subsample],
                      c=abs_err_v[::subsample], cmap="RdYlGn_r",
                      s=5, alpha=0.50, vmin=0, vmax=90, linewidths=0)
    ax_b.plot([0, 360], [0, 360], color="#1E40AF", lw=1.5, ls="--",
              alpha=0.7, label="Perfect (y = x)")
    cbar_s = plt.colorbar(sc, ax=ax_b, fraction=0.04, pad=0.01)
    cbar_s.set_label("|Angular error| (°)", fontsize=8.5, color=TXT_BLK, fontweight="bold")
    cbar_s.ax.tick_params(labelsize=8, colors=TXT_BLK)
    ax_b.set_xlabel("ERA5 wind direction (°)",      fontsize=10, color=TXT_BLK, fontweight="bold")
    ax_b.set_ylabel("Inferred spread direction (°)", fontsize=10, color=TXT_BLK, fontweight="bold")
    ax_b.set_title(f"Inferred vs ERA5 Direction\nCirc. corr = {ang_err['circ_corr']:.3f}",
                   fontsize=10, color=TXT_BLK, fontweight="bold", pad=6)
    ax_b.legend(fontsize=8.5, frameon=True, facecolor=WHITE, edgecolor=BORD)
    ax_b.set_xlim(0, 360); ax_b.set_ylim(0, 360)
    ax_b.set_xticks([0,90,180,270,360]); ax_b.set_yticks([0,90,180,270,360])
    ax_b.set_xticklabels(["N","E","S","W","N"]); ax_b.set_yticklabels(["N","E","S","W","N"])
    ax_b.set_facecolor(AX_BG)
    ax_b.spines[["top","right"]].set_visible(False)
    ax_b.spines[["left","bottom"]].set_color(BORD)
    ax_b.tick_params(colors=TXT_BLK, labelsize=9)
    ax_b.grid(color="#E2E8F0", lw=0.6)

    # (c) Polar rose: inferred (purple) vs ERA5 (blue)
    ax_c = fig.add_subplot(gs[2], projection="polar")
    ax_c.set_theta_zero_location("N"); ax_c.set_theta_direction(-1)
    n_rose  = 16
    edges_r = np.linspace(0, 2*np.pi, n_rose+1)
    theta_c = (edges_r[:-1] + edges_r[1:]) / 2
    width_r = 2*np.pi / n_rose

    for vals, col, lbl in [
        (np.deg2rad(dir_inf_v), C_INF,  "Inferred (model)"),
        (np.deg2rad(dir_era_v), C_WIND, "ERA5 actual"),
    ]:
        counts_r = np.histogram(vals, bins=edges_r)[0].astype(float)
        counts_r /= counts_r.max() + 1e-6
        ax_c.bar(theta_c, counts_r, width=width_r*0.85,
                 color=col, alpha=0.65, edgecolor=WHITE, lw=0.4, label=lbl)

    ax_c.set_xticks(np.deg2rad([0,45,90,135,180,225,270,315]))
    ax_c.set_xticklabels(["N","NE","E","SE","S","SW","W","NW"], fontsize=9)
    ax_c.set_title("Directional Rose\n(normalised count)",
                   fontsize=10, color=TXT_BLK, fontweight="bold", pad=20)
    ax_c.set_facecolor("#F0F5FF")
    ax_c.tick_params(colors=TXT_BLK, labelsize=8)
    ax_c.legend(loc="lower left", fontsize=8, frameon=True,
                facecolor=WHITE, edgecolor=BORD,
                bbox_to_anchor=(-0.12, -0.12))

    # (d) Inferred magnitude histogram
    ax_d = fig.add_subplot(gs[3])
    ax_d.hist(mag_inf_v, bins=40, color=C_INF, alpha=0.80, edgecolor=WHITE, linewidth=0.4)
    ax_d.axvline(float(np.median(mag_inf_v)), color="#DC2626", lw=2, linestyle="--",
                 label=f"Median {np.median(mag_inf_v):.3f}")
    ax_d.axvline(float(np.mean(mag_inf_v)),   color="#CA8A04", lw=2, linestyle=":",
                 label=f"Mean {np.mean(mag_inf_v):.3f}")
    ax_d.set_xlabel("Inferred resultant magnitude", fontsize=10, color=TXT_BLK, fontweight="bold")
    ax_d.set_ylabel("Fire pixel count",             fontsize=10, color=TXT_BLK, fontweight="bold")
    ax_d.set_title("Resultant Magnitude Distribution\n"
                   "(low = uncertain; high = clear spread signal)",
                   fontsize=10, color=TXT_BLK, fontweight="bold", pad=6)
    ax_d.legend(fontsize=8.5, frameon=True, facecolor=WHITE, edgecolor=BORD)
    ax_d.set_facecolor(AX_BG)
    ax_d.spines[["top","right"]].set_visible(False)
    ax_d.spines[["left","bottom"]].set_color(BORD)
    ax_d.tick_params(colors=TXT_BLK, labelsize=9)
    ax_d.grid(axis="y", color="#E2E8F0", lw=0.6)
    ax_d.text(0.97, 0.97,
              f"n = {len(mag_inf_v):,}\nmean = {np.mean(mag_inf_v):.3f}\n"
              f"std  = {np.std(mag_inf_v):.3f}",
              transform=ax_d.transAxes, ha="right", va="top",
              fontsize=8.5, fontfamily="monospace", color=TXT_BLK,
              bbox=dict(boxstyle="round,pad=0.35", facecolor=WHITE,
                        edgecolor=BORD, alpha=0.9))
    _watermark(fig)

    if out_path:
        fig.savefig(out_path, dpi=165, bbox_inches="tight",
                    facecolor=WHITE, edgecolor="none")
        print(f"  ✓  {os.path.basename(out_path):<55} "
              f"{os.path.getsize(out_path)//1024:>5} KB")
    return fig


# ════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ════════════════════════════════════════════════════════════════════════════

def run_pipeline(mask, era5, era5_vn, lats, lons, ist, sf, trips, sprd_arr,
                 region=None, ph=None, out_dir=None):
    if out_dir is None:
        out_dir = FIGS

    # Best OCT-NOV triplet (highest spread count = 2 Nov 16:00 context)
    oct_bool  = sf[trips] == 1
    oct_trips = trips[oct_bool]; oct_sprd = sprd_arr[oct_bool]
    sorted_indices = np.argsort(oct_sprd)[::-1]
    best_i    = int(sorted_indices[3] )
    k         = int(oct_trips[best_i])
    n_spread  = int(oct_sprd[best_i])
    ist_label = str(ist[k])[:16]
    print(f"\n  Triplet: k={k}  ist={ist_label}  spread={n_spread}")
# sorted_indices = np.argsort(best_i)[::-1]

# # Extract ranks
# best_idx = sorted_indices[0]  
    n_lat, n_lon = mask.shape[1], mask.shape[2]
    fire_cells   = np.argwhere(mask[k] == 1)
    rows_ij      = fire_cells.astype(np.int32)

    # ── Real model inference (no leakage) ─────────────────────────────────
    pred_spread, dir_probs, rows_ij_model, models_ok = run_real_inference(
        mask, era5, era5_vn, k
    )

    if not models_ok:
        # Fallback: simulate (leakage — only for debugging without model files)
        print("  [Fallback] Using simulated dir_probs — results are NOT real predictions")
        dir_probs   = simulate_dir_probs_from_ground_truth(mask, k, rows_ij)
        rows_ij_model = rows_ij

        # Build pred_spread from thresholded simulated probs
        dir_vec_arr = [(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]
        pred_spread = np.zeros((n_lat, n_lon), np.float32)
        thr_probs   = (dir_probs > 0.5).astype(np.float32)
        for si, (ri, ci) in enumerate(rows_ij_model):
            for di, (dr, dc) in enumerate(dir_vec_arr):
                if thr_probs[si, di] == 1:
                    ni, nj = ri+dr, ci+dc
                    if 0 <= ni < n_lat and 0 <= nj < n_lon:
                        pred_spread[ni, nj] = 1.0

    print(f"  dir_probs: {dir_probs.shape}  fire cells: {len(rows_ij_model)}")
    print(f"  pred_spread: {int(pred_spread.sum())} pixels  models_ok={models_ok}")

    # ── Wind inference over fire SOURCE pixels (mask[k]==1) ───────────────
    # rows_ij_model are the fire source cells — same ones the model classified
    wind_inf = compute_inferred_wind_field(dir_probs, rows_ij_model, n_lat, n_lon)
    print(f"  Inferred wind: mag range "
          f"[{np.nanmin(wind_inf['mag_inf']):.3f}, {np.nanmax(wind_inf['mag_inf']):.3f}]")

    # ── ERA5 wind at T ─────────────────────────────────────────────────────
    u10, v10, wmag_era5, wdir_era5 = extract_era5_wind(era5, era5_vn, k)
    print(f"  ERA5 wind: speed range [{wmag_era5.min():.2f}, {wmag_era5.max():.2f}] m/s")

    # ── Angular error (over fire source pixels mask[k]==1) ─────────────────
    ang_err = compute_angular_error(wind_inf["dir_inf"], wdir_era5, mask[k])

    print(f"\n  ══ Angular Error Statistics ══")
    print(f"  Mean absolute error   : {ang_err['mean_ae']:.2f}°")
    print(f"  Median absolute error : {ang_err['median_ae']:.2f}°")
    print(f"  Circular correlation  : {ang_err['circ_corr']:.4f}")
    print(f"  Within ±45°           : {ang_err['pct_within_45']:.1f}%")
    print(f"  Within ±90°           : {ang_err['pct_within_90']:.1f}%")
    print(f"  n fire pixels         : {ang_err['n_pixels']:,}")
    print(f"  ════════════════════════════")

    # ── Generate figures ───────────────────────────────────────────────────
    print("\n  Generating figures …")

    plot_prediction_overlay_light(
        mask, pred_spread, k, ist, lats, lons, region, ph,
        out_path=os.path.join(out_dir, "W1_prediction_overlay_light.png"),
        models_ok=models_ok)

    plot_wind_inference_3panel(
        mask, pred_spread, wind_inf, u10, v10, wmag_era5, wdir_era5,
        ang_err, k, lats, lons, ist_label, region, ph,
        out_path=os.path.join(out_dir, "W2_wind_inference_3panel.png"),
        models_ok=models_ok)

    plot_angular_error_map(
        ang_err, lats, lons, ist_label, region, ph,
        out_path=os.path.join(out_dir, "W3_angular_error_map.png"))

    plot_wind_stats_summary(
        wind_inf, wdir_era5, ang_err, mask[k], ist_label,
        out_path=os.path.join(out_dir, "W4_wind_stats_summary.png"))

    return dict(wind_inf=wind_inf, ang_err=ang_err,
                pred_spread=pred_spread, dir_probs=dir_probs,
                models_ok=models_ok)


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("="*65)
    print("  FIRA v3 — Wind Inference (Real XGBoost predictions, no leakage)")
    print("="*65)

    mask  = np.load(f"{OUT}/mask_aligned.npy")
    era5  = np.load(f"{OUT}/era5_aligned.npy")
    evn   = list(np.load(f"{OUT}/era5_varnames.npy", allow_pickle=True))
    ist   = np.load(f"{OUT}/ist_aligned.npy",       allow_pickle=True)
    sf    = np.load(f"{OUT}/season_aligned.npy")
    trips = np.load(f"{OUT}/valid_triplets.npy")
    sprd  = np.load(f"{OUT}/triplet_spread.npy")
    g     = np.load(f"{OUT}/grid.npz")
    lats  = g["lats"].astype(float)
    lons  = g["lons"].astype(float)

    try:
        region = gpd.read_file(SHP_R)
        ph     = gpd.read_file(SHP_P)
        print("  Shapefiles loaded ✓")
    except:
        region = ph = None
        print("  Shapefiles not found — no state borders")

    run_pipeline(mask, era5, evn, lats, lons, ist, sf, trips, sprd,
                 region=region, ph=ph)

    print(f"\n  Output dir: {FIGS}")
    total = 0
    for f in sorted(os.listdir(FIGS)):
        kb = os.path.getsize(os.path.join(FIGS, f)) // 1024
        total += kb
        print(f"    {f:<55}  {kb:>5} KB")
    print(f"  Total: {total//1024:.1f} MB")
    print("="*65)


if __name__ == "__main__":
    main()
