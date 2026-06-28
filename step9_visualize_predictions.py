
"""
step9_visualize_predictions.py  
════════════════════════════════════════════════════════════════════════════

Loads batch outputs from Step 8 and generates:

  VIZ-01  Best-timestamp 7-panel prediction overlay (per-pixel TP/FP/FN)
  VIZ-02  FIRA-paper-style 3×2 local fire evolution panel
  VIZ-03  9-cell pixel neighbourhood visualization (spread + FRP)
  VIZ-04  Spread probability rose diagram (8-direction bar)
  VIZ-05  Punjab–Haryana GADM state-boundary fire maps
  VIZ-06  VIIRS vs Predicted FRP scatter plot
  VIZ-07  FRP distribution comparison histogram
  VIZ-08  Temporal fire count evolution (truth vs pred)
  VIZ-09  Monthly precision / recall / F1 bar chart (APR-MAY vs OCT-NOV)
  VIZ-10  Cumulative spatial error heatmap (FP/FN density)
  VIZ-11  Feature importance dashboard (spread + intensity)
  VIZ-12  Precision–Recall curves (all 8 directional models)
  VIZ-13  Reliability (calibration) diagram for spread models
  VIZ-14  Timestamp leaderboard CSV + top-10 gallery


DEPENDENCIES:
  pip install matplotlib numpy scipy scikit-learn pandas geopandas shapely xgboost joblib


════════════════════════════════════════════════════════════════════════════
"""

import os, json, warnings, logging
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, LogNorm, BoundaryNorm, TwoSlopeNorm
from matplotlib.ticker import LogFormatter
import matplotlib.cm as cm
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score,
    precision_recall_curve, roc_curve
)

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import geopandas as gpd
    from shapely.geometry import box as shapely_box
    HAS_GPD = True
except ImportError:
    HAS_GPD = False
    print("[WARN] geopandas not found — GADM maps will use lat/lon bbox only")

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = "/home/guest/Documents/fira-2models-xgb"
OUT_DIR  = "/home/guest/Documents/fira-2models-xgb/outputs"
PRED_DIR = os.path.join(OUT_DIR, "predictions")
VIZ_DIR  = os.path.join(OUT_DIR, "visualizations")

DIRS_VIZ = [
    "prediction_examples", "spread_metrics", "intensity_metrics",
    "spatial_maps", "temporal_analysis", "explainability"
]
for d in DIRS_VIZ:
    os.makedirs(os.path.join(VIZ_DIR, d), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUT_DIR, "logs", "step9.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

DIR_ORDER = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

# ── Plot style ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "#1a1a1a",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

FIRE_CMAP = plt.cm.hot
FRP_CMAP  = plt.cm.turbo
ERR_CMAP  = plt.cm.RdBu_r


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_all():
    """Load all batch prediction arrays + grid + metadata."""
    log.info("Loading data...")

    g        = np.load(os.path.join(OUT_DIR, "grid.npz"))
    lats     = g["lats"].astype(float)
    lons     = g["lons"].astype(float)

    mask     = np.load(os.path.join(OUT_DIR, "mask_aligned.npy"))
    ts_unix  = np.load(os.path.join(OUT_DIR, "ts_aligned.npy"))
    ist_arr  = np.load(os.path.join(OUT_DIR, "ist_aligned.npy"), allow_pickle=True)
    sf       = np.load(os.path.join(OUT_DIR, "season_aligned.npy"))
    trips    = np.load(os.path.join(OUT_DIR, "valid_triplets.npy"))

    pred_mask = np.load(os.path.join(PRED_DIR, "batch_pred_mask.npy"))
    true_mask = np.load(os.path.join(PRED_DIR, "batch_true_mask.npy"))
    pred_frp  = np.load(os.path.join(PRED_DIR, "batch_pred_frp.npy"))
    true_frp  = np.load(os.path.join(PRED_DIR, "batch_true_frp.npy"))
    spread_pr = np.load(os.path.join(PRED_DIR, "batch_spread_probs.npy"))

    with open(os.path.join(PRED_DIR, "batch_meta.json")) as f:
        meta_list = json.load(f)

    log.info(f"Loaded {len(trips)} triplets  grid={len(lats)}×{len(lons)}")
    log.info(f"pred_mask shape: {pred_mask.shape}")
    log.info(f"spread_probs shape: {spread_pr.shape}")

    return dict(
        lats=lats, lons=lons, mask=mask, ts_unix=ts_unix, ist_arr=ist_arr,
        sf=sf, trips=trips, pred_mask=pred_mask, true_mask=true_mask,
        pred_frp=pred_frp, true_frp=true_frp, spread_probs=spread_pr,
        meta=meta_list
    )


def per_triplet_metrics(pred_mask, true_mask, pred_frp, true_frp):
    """Return per-triplet spread F1 and FRP MAE arrays."""
    n = len(pred_mask)
    f1s  = np.zeros(n)
    maes = np.full(n, np.nan)
    for i in range(n):
        y_p = pred_mask[i].ravel()
        y_t = true_mask[i].ravel()
        f1s[i] = f1_score(y_t, y_p, zero_division=0)
        vmask = true_frp[i] > 0
        if vmask.sum() >= 3:
            maes[i] = mean_absolute_error(true_frp[i][vmask], pred_frp[i][vmask])
    return f1s, maes


def load_gadm(data_dir):
    """Load Punjab + Haryana from GADM shapefile. Returns GeoDataFrame or None."""
    if not HAS_GPD:
        return None
    candidates = [
        os.path.join(data_dir, "gadm", "gadm41_IND_1.shp"),
        os.path.join(data_dir, "gadm", "gadm41_1.shp"),
        os.path.join(data_dir, "gadm41_IND_1.shp"),
        os.path.join(data_dir, "gadm41_1.shp"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                gdf = gpd.read_file(path)
                states = gdf[gdf["NAME_1"].isin(["Punjab", "Haryana"])].copy()
                if len(states) > 0:
                    log.info(f"GADM loaded: {path}  ({len(states)} states)")
                    return states
            except Exception as e:
                log.warning(f"GADM load failed: {e}")
    log.warning("GADM shapefile not found — using lat/lon bbox")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Colormap helpers
# ══════════════════════════════════════════════════════════════════════════════

def make_error_rgb(pred_m, true_m):
    """
    Returns RGB image:
      TP = green  (0.2,0.8,0.2)
      FP = red    (0.9,0.15,0.15)
      FN = yellow (1.0,0.85,0.0)
      TN = near-black (0.08,0.08,0.08)
    """
    tp = (pred_m == 1) & (true_m == 1)
    fp = (pred_m == 1) & (true_m == 0)
    fn = (pred_m == 0) & (true_m == 1)
    rgb = np.zeros((*pred_m.shape, 3), dtype=np.float32)
    rgb[tp]  = [0.20, 0.80, 0.20]
    rgb[fp]  = [0.90, 0.15, 0.15]
    rgb[fn]  = [1.00, 0.85, 0.00]
    rgb[~(tp | fp | fn)] = [0.08, 0.08, 0.08]
    return rgb


def fire_rgb(mask_2d):
    """Binary mask → orange-on-black RGB."""
    rgb = np.zeros((*mask_2d.shape, 3), dtype=np.float32)
    rgb[mask_2d == 1] = [1.0, 0.45, 0.0]
    return rgb


def ax_extent(lats, lons):
    return [lons[0], lons[-1], lats[0], lats[-1]]


def add_state_boundary(ax, gadm_gdf, color="white", lw=1.0):
    if gadm_gdf is not None:
        gadm_gdf.boundary.plot(ax=ax, color=color, linewidth=lw)


def savefig(fig, subdir, fname):
    path = os.path.join(VIZ_DIR, subdir, fname)
    fig.savefig(path)
    plt.close(fig)
    log.info(f"  Saved → {os.path.relpath(path, BASE_DIR)}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-01  Best-timestamp 7-panel prediction overlay
# ══════════════════════════════════════════════════════════════════════════════

def viz_01_best_overlay(data, f1s, gadm_gdf, top_n=3):
    log.info("\n[VIZ-01] Best-timestamp 7-panel prediction overlay")
    lats, lons = data["lats"], data["lons"]
    ext = ax_extent(lats, lons)
    mask = data["mask"]
    trips = data["trips"]
    best_idx = np.argsort(f1s)[::-1][:top_n]

    for rank, bi in enumerate(best_idx):
        k    = int(trips[bi])
        meta = data["meta"][bi]
        ist  = str(data["ist_arr"][k])[:16]
        f1   = f1s[bi]

        m_tm1  = mask[k-1]
        m_t    = mask[k]
        m_tp1  = data["true_mask"][bi]
        m_pred = data["pred_mask"][bi]
        frp_t  = data["true_frp"][bi]
        frp_p  = data["pred_frp"][bi]
        err_rgb = make_error_rgb(m_pred, m_tp1)
        frp_max = max(frp_t.max(), frp_p.max(), 1.0)

        fig = plt.figure(figsize=(22, 6))
        fig.suptitle(
            f"FIRA v3  |  Best Prediction #{rank+1}  |  {ist} IST  |  F1={f1:.3f}",
            fontsize=11, fontweight="bold", color="#222222",
            y=1.01
        )
        axes = fig.subplots(1, 7)

        panels = [
            (fire_rgb(m_tm1),  "T−1 INSAT", None),
            (fire_rgb(m_t),    "T INSAT",   None),
            (fire_rgb(m_tp1),  "T+1 Truth", None),
            (fire_rgb(m_pred), "T+1 Pred",  None),
            (err_rgb,          "Error Map", None),
            (frp_t,            "FRP Truth (MW)", "frp"),
            (frp_p,            "FRP Pred (MW)",  "frp"),
        ]

        frp_norm = LogNorm(vmin=1, vmax=max(frp_max, 10))

        for ax, (img, title, kind) in zip(axes, panels):
            ax.set_title(title, fontsize=9, pad=3)
            ax.set_xticks([]); ax.set_yticks([])
            if kind == "frp":
                masked = np.ma.masked_where(img <= 0, img)
                im = ax.imshow(np.flipud(masked), extent=ext, origin="upper",
                               cmap=FRP_CMAP, norm=frp_norm, aspect="auto")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                             format=LogFormatter(minor_thresholds=(2, 0.5)))
            else:
                ax.imshow(np.flipud(img), extent=ext, origin="upper",
                          aspect="auto", interpolation="nearest")
            add_state_boundary(ax, gadm_gdf)

        # Legend for error panel
        legend_patches = [
            mpatches.Patch(color=(0.20,0.80,0.20), label="TP"),
            mpatches.Patch(color=(0.90,0.15,0.15), label="FP"),
            mpatches.Patch(color=(1.00,0.85,0.00), label="FN"),
            mpatches.Patch(color=(0.08,0.08,0.08), label="TN"),
        ]
        axes[4].legend(handles=legend_patches, loc="lower right",
                       fontsize=7, framealpha=0.6, facecolor="#333333",
                       labelcolor="white")

        fig.tight_layout()
        savefig(fig, "prediction_examples", f"viz01_best_overlay_rank{rank+1}.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-02  FIRA-paper-style 3×2 local fire evolution
# ══════════════════════════════════════════════════════════════════════════════

def viz_02_paper_style_panel(data, f1s, top_n=2):
    log.info("\n[VIZ-02] FIRA-paper-style 3×2 panel")
    lats, lons = data["lats"], data["lons"]
    ext = ax_extent(lats, lons)
    mask = data["mask"]
    trips = data["trips"]
    best_idx = np.argsort(f1s)[::-1][:top_n]

    fig = plt.figure(figsize=(14, top_n * 5.5))
    outer = gridspec.GridSpec(top_n, 1, hspace=0.35)
    fig.suptitle("FIRA v3 — Fire Spread Prediction  (paper style)",
                 fontsize=12, fontweight="bold")

    for row, bi in enumerate(best_idx):
        k    = int(trips[bi])
        ist  = str(data["ist_arr"][k])[:16]
        f1   = f1s[bi]

        m_tm1  = mask[k-1]
        m_t    = mask[k]
        m_tp1  = data["true_mask"][bi]
        m_pred = data["pred_mask"][bi]
        frp_p  = data["pred_frp"][bi]

        inner = gridspec.GridSpecFromSubplotSpec(
            2, 3, subplot_spec=outer[row], wspace=0.08, hspace=0.25
        )

        titles_row1 = [f"Observation T−1 → T  ({ist})", "T+1 Spread Truth", "T+1 Spread Pred (F1={:.3f})".format(f1)]
        titles_row2 = ["T Fire State",                   "T+1 FRP Truth",    "T+1 Predicted FRP"]
        imgs_row1  = [fire_rgb(m_tm1), fire_rgb(m_tp1), fire_rgb(m_pred)]
        frp_max    = max(data["true_frp"][bi].max(), frp_p.max(), 1.0)
        frp_norm   = LogNorm(vmin=1, vmax=max(frp_max, 10))

        for col in range(3):
            ax1 = fig.add_subplot(inner[0, col])
            ax1.imshow(np.flipud(imgs_row1[col]), extent=ext, origin="upper",
                       aspect="auto", interpolation="nearest")
            ax1.set_title(titles_row1[col], fontsize=8)
            ax1.set_xticks([]); ax1.set_yticks([])

            ax2 = fig.add_subplot(inner[1, col])
            if col == 0:
                ax2.imshow(np.flipud(fire_rgb(m_t)), extent=ext, origin="upper",
                           aspect="auto", interpolation="nearest")
            else:
                frp_src = data["true_frp"][bi] if col == 1 else frp_p
                masked = np.ma.masked_where(frp_src <= 0, frp_src)
                im = ax2.imshow(np.flipud(masked), extent=ext, origin="upper",
                                cmap=FRP_CMAP, norm=frp_norm, aspect="auto")
                plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.02,
                             label="FRP (MW)" if col == 2 else "",
                             format=LogFormatter(minor_thresholds=(2, 0.5)))
            ax2.set_title(titles_row2[col], fontsize=8)
            ax2.set_xticks([]); ax2.set_yticks([])

    savefig(fig, "prediction_examples", "viz02_paper_style_panel.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-03  9-cell pixel neighbourhood (3×3 patch)
# ══════════════════════════════════════════════════════════════════════════════

def viz_03_pixel_neighbourhood(data, f1s):
    log.info("\n[VIZ-03] 9-cell pixel neighbourhood visualization")
    mask  = data["mask"]
    trips = data["trips"]
    lats, lons = data["lats"], data["lons"]
    best_idx = int(np.argmax(f1s))
    k  = int(trips[best_idx])
    ist = str(data["ist_arr"][k])[:16]

    m_t    = mask[k]
    m_tp1  = data["true_mask"][best_idx]
    m_pred = data["pred_mask"][best_idx]
    frp_p  = data["pred_frp"][best_idx]
    frp_t  = data["true_frp"][best_idx]

    fire_positions = np.argwhere(m_t == 1)
    if len(fire_positions) == 0:
        log.warning("  No fire pixels — skipping VIZ-03")
        return

    # Pick pixel with most active neighbours
    strongest = None
    best_nbr  = -1
    n_lat, n_lon = len(lats), len(lons)
    for (i, j) in fire_positions:
        if i < 2 or i >= n_lat-2 or j < 2 or j >= n_lon-2:
            continue
        nbr = int(m_t[i-1:i+2, j-1:j+2].sum())
        if nbr > best_nbr:
            best_nbr = nbr
            strongest = (i, j)

    if strongest is None:
        strongest = tuple(fire_positions[0])

    ci, cj = strongest
    R = 1   # 3×3 patch radius

    def patch(arr2d):
        return arr2d[ci-R:ci+R+1, cj-R:cj+R+1].copy()

    panels = [
        (fire_rgb(patch(m_t)),    "T  Observed fire"),
        (fire_rgb(patch(m_tp1)),  "T+1  Spread truth"),
        (fire_rgb(patch(m_pred)), "T+1  Spread pred"),
        (patch(frp_t),            "T+1  FRP truth (MW)"),
        (patch(frp_p),            "T+1  FRP pred (MW)"),
        (patch(frp_p) - patch(frp_t), "T+1  FRP error (MW)"),
    ]
    frp_max_val = max(frp_t.max(), frp_p.max(), 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(9, 6.5))
    fig.suptitle(
        f"FIRA v3 — 3×3 Pixel Neighbourhood  |  centre=({lats[ci]:.3f}°N, {lons[cj]:.3f}°E)  |  {ist} IST",
        fontsize=10, fontweight="bold"
    )

    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
        ax.axhline(R, color="gray", lw=0.4, alpha=0.5)
        ax.axvline(R, color="gray", lw=0.4, alpha=0.5)

        if "FRP" in title and "error" not in title.lower():
            masked = np.ma.masked_where(img <= 0, img)
            im = ax.imshow(masked, cmap=FRP_CMAP,
                           norm=LogNorm(vmin=1, vmax=max(frp_max_val, 10)),
                           interpolation="nearest")
            plt.colorbar(im, ax=ax, fraction=0.06)
        elif "error" in title.lower():
            err_abs = np.abs(img).max()
            err_abs = max(err_abs, 1.0)
            im = ax.imshow(img, cmap=ERR_CMAP,
                           norm=TwoSlopeNorm(vmin=-err_abs, vcenter=0, vmax=err_abs),
                           interpolation="nearest")
            plt.colorbar(im, ax=ax, fraction=0.06)
        else:
            ax.imshow(img, interpolation="nearest", aspect="equal")

        # Mark centre cell
        rect = plt.Rectangle((R-0.5, R-0.5), 1, 1,
                              linewidth=1.8, edgecolor="cyan", facecolor="none")
        ax.add_patch(rect)

        # Label cells with direction letters
        dir_map = {(1,0):"N",(1,1):"NE",(0,1):"E",(-1,1):"SE",
                   (-1,0):"S",(-1,-1):"SW",(0,-1):"W",(1,-1):"NW"}
        for (di, dj), label in dir_map.items():
            px, py = R + dj, R - di
            if 0 <= px <= 2 and 0 <= py <= 2:
                ax.text(px, py, label, ha="center", va="center",
                        fontsize=7, color="white", alpha=0.6)
        ax.text(R, R, "●", ha="center", va="center", fontsize=10, color="cyan")

    fig.tight_layout()
    savefig(fig, "prediction_examples", "viz03_pixel_neighbourhood.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-04  Spread probability rose diagram
# ══════════════════════════════════════════════════════════════════════════════

def viz_04_spread_rose(data, f1s):
    log.info("\n[VIZ-04] Spread probability rose diagram")
    trips = data["trips"]
    mask  = data["mask"]
    best_idx = int(np.argmax(f1s))
    k = int(trips[best_idx])
    ist = str(data["ist_arr"][k])[:16]

    sp = data["spread_probs"][best_idx]    # [n_lat, n_lon, 8]
    m_t = mask[k]
    fire_pos = np.argwhere(m_t == 1)

    if len(fire_pos) == 0:
        log.warning("  No fire pixels — skipping VIZ-04")
        return

    # Average probs over all fire cells
    fire_probs = np.array([sp[i, j, :] for (i, j) in fire_pos])
    mean_probs = fire_probs.mean(axis=0)
    max_probs  = fire_probs.max(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(f"FIRA v3 — Spread Probability Rose  |  {ist} IST  |  n_fire={len(fire_pos)}",
                 fontsize=10, fontweight="bold")

    colors_mean = plt.cm.YlOrRd(mean_probs / max(mean_probs.max(), 1e-3))
    colors_max  = plt.cm.YlOrRd(max_probs  / max(max_probs.max(),  1e-3))

    for ax, probs, colors, title in [
        (axes[0], mean_probs, colors_mean, "Mean spread probability\n(averaged over all fire cells)"),
        (axes[1], max_probs,  colors_max,  "Max spread probability\n(max over all fire cells)"),
    ]:
        bars = ax.bar(DIR_ORDER, probs, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("Spread Direction", fontsize=9)
        ax.set_ylabel("Probability", fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.set_facecolor("#1a1a1a")
        ax.yaxis.grid(True, alpha=0.3, color="gray")
        ax.set_axisbelow(True)

        for bar, p in zip(bars, probs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{p:.2f}", ha="center", va="bottom", fontsize=8, color="white")

        # Threshold line
        ax.axhline(0.35, color="cyan", lw=1.2, ls="--", label="Default threshold 0.35")
        ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    savefig(fig, "spread_metrics", "viz04_spread_rose.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-05  Punjab–Haryana GADM state-boundary fire maps
# ══════════════════════════════════════════════════════════════════════════════

def viz_05_gadm_fire_maps(data, f1s, gadm_gdf):
    log.info("\n[VIZ-05] Punjab–Haryana state-boundary fire maps")
    lats, lons = data["lats"], data["lons"]
    mask  = data["mask"]
    trips = data["trips"]
    ext   = ax_extent(lats, lons)
    best_idx = int(np.argmax(f1s))
    k    = int(trips[best_idx])
    ist  = str(data["ist_arr"][k])[:16]
    f1   = f1s[best_idx]

    m_t    = mask[k]
    m_tp1  = data["true_mask"][best_idx]
    m_pred = data["pred_mask"][best_idx]
    frp_p  = data["pred_frp"][best_idx]
    err_rgb = make_error_rgb(m_pred, m_tp1)
    frp_max = max(frp_p.max(), 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle(
        f"FIRA v3 — Punjab–Haryana Fire Prediction  |  {ist} IST  |  F1={f1:.3f}",
        fontsize=11, fontweight="bold"
    )

    def setup_ax(ax, title):
        ax.set_title(title, fontsize=10)
        ax.set_xlim(lons[0], lons[-1])
        ax.set_ylim(lats[0], lats[-1])
        ax.set_xlabel("Longitude", fontsize=8)
        ax.set_ylabel("Latitude", fontsize=8)
        ax.set_facecolor("#0d1117")
        ax.tick_params(labelsize=7)

    # Panel 1: current fire + truth T+1
    ax = axes[0]
    setup_ax(ax, "T Fire (orange) + T+1 Truth (red)")
    ax.imshow(np.flipud(fire_rgb(m_t)), extent=ext, origin="upper",
              aspect="auto", alpha=0.9)
    fn_overlay = np.zeros((*m_tp1.shape, 4), dtype=np.float32)
    fn_overlay[(m_tp1 == 1) & (m_t == 0)] = [1.0, 0.0, 0.0, 0.7]
    ax.imshow(np.flipud(fn_overlay), extent=ext, origin="upper", aspect="auto")
    add_state_boundary(ax, gadm_gdf)

    # Panel 2: spread error map
    ax = axes[1]
    setup_ax(ax, "Spread Error (TP/FP/FN)")
    ax.imshow(np.flipud(err_rgb), extent=ext, origin="upper",
              aspect="auto", interpolation="nearest")
    add_state_boundary(ax, gadm_gdf)
    patches = [
        mpatches.Patch(color=(0.20,0.80,0.20), label="TP"),
        mpatches.Patch(color=(0.90,0.15,0.15), label="FP"),
        mpatches.Patch(color=(1.00,0.85,0.00), label="FN"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=8, framealpha=0.7)

    # Panel 3: predicted FRP
    ax = axes[2]
    setup_ax(ax, "Predicted FRP (MW)")
    masked_frp = np.ma.masked_where(frp_p <= 0, frp_p)
    im = ax.imshow(np.flipud(masked_frp), extent=ext, origin="upper",
                   cmap=FRP_CMAP, norm=LogNorm(vmin=1, vmax=max(frp_max, 10)),
                   aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="FRP (MW)")
    add_state_boundary(ax, gadm_gdf)

    fig.tight_layout()
    savefig(fig, "spatial_maps", "viz05_gadm_fire_maps.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-06  VIIRS vs Predicted FRP scatter
# ══════════════════════════════════════════════════════════════════════════════

def viz_06_frp_scatter(data):
    log.info("\n[VIZ-06] VIIRS vs Predicted FRP scatter")
    true_frp = data["true_frp"]
    pred_frp = data["pred_frp"]

    vmask = true_frp > 0
    if vmask.sum() < 10:
        log.warning("  Not enough VIIRS FRP pixels — skipping VIZ-06")
        return

    y_t = true_frp[vmask].ravel()
    y_p = pred_frp[vmask].ravel()

    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae  = float(mean_absolute_error(y_t, y_p))
    r    = float(np.corrcoef(y_t, y_p)[0, 1]) if len(y_t) > 1 else 0.0
    r2   = float(r2_score(y_t, y_p))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("FIRA v3 — FRP: VIIRS Ground Truth vs Prediction",
                 fontsize=11, fontweight="bold")

    for ax, xscale, yscale, title in [
        (axes[0], "linear", "linear", "Linear scale"),
        (axes[1], "log",    "log",    "Log scale"),
    ]:
        ax.scatter(y_t, y_p, s=4, alpha=0.35, color="#f57c00", rasterized=True)
        lo = min(y_t.min(), y_p.min()) * 0.9
        hi = max(y_t.max(), y_p.max()) * 1.1
        ax.plot([lo, hi], [lo, hi], "c--", lw=1.2, label="y = x")
        ax.set_xscale(xscale); ax.set_yscale(yscale)
        ax.set_xlabel("VIIRS FRP (MW)", fontsize=9)
        ax.set_ylabel("Predicted FRP (MW)", fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.set_facecolor("#1a1a1a")
        ax.legend(fontsize=8)
        stats_text = f"RMSE={rmse:.1f} MW\nMAE={mae:.1f} MW\nPearson R={r:.3f}\nR²={r2:.3f}"
        ax.text(0.03, 0.97, stats_text, transform=ax.transAxes,
                va="top", ha="left", fontsize=8,
                bbox=dict(boxstyle="round", fc="#2a2a2a", ec="gray", alpha=0.85),
                color="white")

    fig.tight_layout()
    savefig(fig, "intensity_metrics", "viz06_frp_scatter.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-07  FRP distribution comparison
# ══════════════════════════════════════════════════════════════════════════════

def viz_07_frp_distribution(data):
    log.info("\n[VIZ-07] FRP distribution comparison")
    true_frp = data["true_frp"]
    pred_frp = data["pred_frp"]
    true_vals = true_frp[true_frp > 0].ravel()
    pred_vals = pred_frp[pred_frp > 0].ravel()

    if len(true_vals) < 5 or len(pred_vals) < 5:
        log.warning("  Not enough FRP values — skipping VIZ-07")
        return

    bins = np.logspace(np.log10(0.1), np.log10(max(true_vals.max(), pred_vals.max(), 10) * 1.2), 50)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(true_vals, bins=bins, alpha=0.65, color="#4caf50", label=f"VIIRS Truth  (n={len(true_vals):,})")
    ax.hist(pred_vals, bins=bins, alpha=0.55, color="#ff7043", label=f"Predicted    (n={len(pred_vals):,})")
    ax.set_xscale("log")
    ax.set_xlabel("FRP (MW)", fontsize=10)
    ax.set_ylabel("Pixel count", fontsize=10)
    ax.set_title("FIRA v3 — FRP Distribution: Truth vs Prediction", fontsize=11, fontweight="bold")
    ax.set_facecolor("#1a1a1a")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3, color="gray")
    ax.axvline(10,  color="cyan",  lw=1, ls="--", label="10 MW")
    ax.axvline(100, color="yellow", lw=1, ls="--", label="100 MW")
    ax.legend(fontsize=8)

    fig.tight_layout()
    savefig(fig, "intensity_metrics", "viz07_frp_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-08  Temporal fire count evolution
# ══════════════════════════════════════════════════════════════════════════════

def viz_08_temporal_fire_count(data):
    log.info("\n[VIZ-08] Temporal fire count evolution")
    trips    = data["trips"]
    mask     = data["mask"]
    ist_arr  = data["ist_arr"]
    pred_m   = data["pred_mask"]
    true_m   = data["true_mask"]
    n = len(trips)

    times        = [str(ist_arr[int(trips[i])])[:16] for i in range(n)]
    true_counts  = [int(true_m[i].sum())  for i in range(n)]
    pred_counts  = [int(pred_m[i].sum())  for i in range(n)]
    obs_counts_t = [int(mask[int(trips[i])].sum()) for i in range(n)]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("FIRA v3 — Fire Count Evolution: Truth vs Prediction", fontsize=11, fontweight="bold")

    x = np.arange(n)
    ax = axes[0]
    ax.plot(x, obs_counts_t, color="#ff9800", lw=1.5, label="Observed @ T (INSAT)")
    ax.plot(x, true_counts,  color="#4caf50", lw=1.5, ls="--", label="True T+1 fire count")
    ax.plot(x, pred_counts,  color="#f44336", lw=1.2, ls=":",  label="Predicted T+1 fire count")
    ax.set_ylabel("Fire pixel count", fontsize=9)
    ax.legend(fontsize=8)
    ax.set_facecolor("#1a1a1a")
    ax.yaxis.grid(True, alpha=0.3, color="gray")
    ax.set_axisbelow(True)

    # F1 per triplet
    f1s_per = [f1_score(true_m[i].ravel(), pred_m[i].ravel(), zero_division=0) for i in range(n)]
    ax2 = axes[1]
    ax2.bar(x, f1s_per, color="#42a5f5", alpha=0.8, width=0.7)
    ax2.axhline(np.mean(f1s_per), color="yellow", lw=1.5, ls="--",
                label=f"Mean F1={np.mean(f1s_per):.3f}")
    ax2.set_ylabel("Spread F1 score", fontsize=9)
    ax2.set_xlabel("Triplet index", fontsize=9)
    ax2.set_ylim(0, 1.0)
    ax2.legend(fontsize=8)
    ax2.set_facecolor("#1a1a1a")
    ax2.yaxis.grid(True, alpha=0.3, color="gray")
    ax2.set_axisbelow(True)

    # Tick labels (sparse)
    step = max(1, n // 15)
    ax2.set_xticks(x[::step])
    ax2.set_xticklabels(times[::step], rotation=35, ha="right", fontsize=7)

    fig.tight_layout()
    savefig(fig, "temporal_analysis", "viz08_temporal_fire_count.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-09  Monthly precision / recall / F1 bar chart
# ══════════════════════════════════════════════════════════════════════════════

def viz_09_monthly_metrics(data):
    log.info("\n[VIZ-09] Monthly precision / recall / F1")
    trips  = data["trips"]
    sf     = data["sf"]
    pred_m = data["pred_mask"]
    true_m = data["true_mask"]

    results = {}
    for season_flag, season_name in [(0, "APR_MAY"), (1, "OCT_NOV")]:
        indices = [i for i, k in enumerate(trips) if sf[int(k)] == season_flag]
        if not indices:
            continue
        y_p = np.concatenate([pred_m[i].ravel() for i in indices])
        y_t = np.concatenate([true_m[i].ravel() for i in indices])
        results[season_name] = dict(
            prec = float(precision_score(y_t, y_p, zero_division=0)),
            rec  = float(recall_score(y_t,    y_p, zero_division=0)),
            f1   = float(f1_score(y_t,         y_p, zero_division=0)),
            n    = len(indices),
        )

    if not results:
        log.warning("  No season data — skipping VIZ-09")
        return

    seasons  = list(results.keys())
    prec_vals = [results[s]["prec"] for s in seasons]
    rec_vals  = [results[s]["rec"]  for s in seasons]
    f1_vals   = [results[s]["f1"]   for s in seasons]
    n_vals    = [results[s]["n"]    for s in seasons]

    x = np.arange(len(seasons))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - width, prec_vals, width, label="Precision", color="#29b6f6", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x,         rec_vals,  width, label="Recall",    color="#66bb6a", edgecolor="white", linewidth=0.5)
    b3 = ax.bar(x + width, f1_vals,   width, label="F1",        color="#ffa726", edgecolor="white", linewidth=0.5)

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n={n})" for s, n in zip(seasons, n_vals)], fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("FIRA v3 — Spread Performance by Season", fontsize=11, fontweight="bold")
    ax.set_facecolor("#1a1a1a")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3, color="gray")
    ax.set_axisbelow(True)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8, color="white")

    fig.tight_layout()
    savefig(fig, "spread_metrics", "viz09_monthly_metrics.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-10  Cumulative spatial error heatmap
# ══════════════════════════════════════════════════════════════════════════════

def viz_10_spatial_error_heatmap(data, gadm_gdf):
    log.info("\n[VIZ-10] Cumulative spatial error heatmap")
    lats, lons = data["lats"], data["lons"]
    ext = ax_extent(lats, lons)
    pred_m = data["pred_mask"]
    true_m = data["true_mask"]
    n = len(pred_m)

    fp_map = np.zeros((len(lats), len(lons)), dtype=np.float32)
    fn_map = np.zeros_like(fp_map)
    tp_map = np.zeros_like(fp_map)

    for i in range(n):
        fp_map += ((pred_m[i] == 1) & (true_m[i] == 0)).astype(np.float32)
        fn_map += ((pred_m[i] == 0) & (true_m[i] == 1)).astype(np.float32)
        tp_map += ((pred_m[i] == 1) & (true_m[i] == 1)).astype(np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"FIRA v3 — Cumulative Spatial Error Heatmap  (n={n} triplets)",
                 fontsize=11, fontweight="bold")

    for ax, arr, title, cmap, label in [
        (axes[0], tp_map, "True Positive Count", plt.cm.Greens, "TP count"),
        (axes[1], fp_map, "False Positive Count (overpred)", plt.cm.Reds,   "FP count"),
        (axes[2], fn_map, "False Negative Count (missed)",   plt.cm.Blues,  "FN count"),
    ]:
        masked = np.ma.masked_where(arr == 0, arr)
        vmax   = max(arr.max(), 1.0)
        im = ax.imshow(np.flipud(masked), extent=ext, origin="upper",
                       cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Longitude", fontsize=8)
        ax.set_ylabel("Latitude", fontsize=8)
        ax.set_facecolor("#0d1117")
        add_state_boundary(ax, gadm_gdf)

    fig.tight_layout()
    savefig(fig, "spatial_maps", "viz10_spatial_error_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-11  Feature importance dashboard
# ══════════════════════════════════════════════════════════════════════════════

def viz_11_feature_importance():
    log.info("\n[VIZ-11] Feature importance dashboard")
    top_n = 20
    sources = [
        (os.path.join(OUT_DIR, "frp_models", "feature_importance_apr_may.csv"), "Intensity — APR_MAY"),
        (os.path.join(OUT_DIR, "frp_models", "feature_importance_oct_nov.csv"), "Intensity — OCT_NOV"),
    ]
    # Also check spread models for joblib
    spread_importances = {}
    for season_key in ["apr_may", "oct_nov"]:
        mdl_dir = os.path.join(OUT_DIR, f"models_{season_key}")
        if not HAS_JOBLIB or not os.path.isdir(mdl_dir):
            continue
        fi_all  = []
        fi_names = None
        fn_path = os.path.join(mdl_dir, "feature_names_rich.npy")
        if os.path.exists(fn_path):
            fi_names = np.load(fn_path, allow_pickle=True)
        for d in DIR_ORDER:
            mp = os.path.join(mdl_dir, f"xgb_{d}.joblib")
            if not os.path.exists(mp):
                continue
            try:
                clf = joblib.load(mp)
                if hasattr(clf, "feature_importances_"):
                    fi_all.append(clf.feature_importances_)
                elif hasattr(clf, "estimator"):
                    fi_all.append(clf.estimator.feature_importances_)
            except Exception:
                pass
        if fi_all:
            mean_fi = np.array(fi_all).mean(axis=0)
            if fi_names is not None and len(fi_names) == len(mean_fi):
                spread_importances[f"Spread — {season_key}"] = (fi_names, mean_fi)

    valid_sources = [(p, t) for p, t in sources if os.path.exists(p)]
    n_panels = len(valid_sources) + len(spread_importances)
    if n_panels == 0:
        log.warning("  No feature importance files found — skipping VIZ-11")
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(max(7, 6 * n_panels), 7))
    if n_panels == 1:
        axes = [axes]
    fig.suptitle("FIRA v3 — Feature Importance Dashboard", fontsize=11, fontweight="bold")

    ax_idx = 0
    for path, title in valid_sources:
        df = pd.read_csv(path).nlargest(top_n, "importance")
        ax = axes[ax_idx]; ax_idx += 1
        bars = ax.barh(range(len(df)), df["importance"].values[::-1],
                       color=plt.cm.viridis(np.linspace(0.2, 0.9, len(df))),
                       edgecolor="white", linewidth=0.3)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df["feature"].values[::-1], fontsize=7)
        ax.set_xlabel("Importance", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_facecolor("#1a1a1a")
        ax.xaxis.grid(True, alpha=0.3, color="gray")
        ax.set_axisbelow(True)

    for title, (fi_names, mean_fi) in spread_importances.items():
        top_idx = np.argsort(mean_fi)[::-1][:top_n]
        ax = axes[ax_idx]; ax_idx += 1
        ax.barh(range(top_n), mean_fi[top_idx][::-1],
                color=plt.cm.plasma(np.linspace(0.2, 0.9, top_n)),
                edgecolor="white", linewidth=0.3)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([fi_names[i] for i in top_idx[::-1]], fontsize=7)
        ax.set_xlabel("Importance", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_facecolor("#1a1a1a")
        ax.xaxis.grid(True, alpha=0.3, color="gray")
        ax.set_axisbelow(True)

    fig.tight_layout()
    savefig(fig, "explainability", "viz11_feature_importance.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-12  Precision–Recall curves (all 8 directional models)
# ══════════════════════════════════════════════════════════════════════════════

def viz_12_pr_curves(data):
    log.info("\n[VIZ-12] Precision–Recall curves")
    trips  = data["trips"]
    true_m = data["true_mask"]
    sp     = data["spread_probs"]   # [N, nlat, nlon, 8]
    mask   = data["mask"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("FIRA v3 — Precision–Recall Curves (8 Spread Directions)",
                 fontsize=11, fontweight="bold")

    DIR_DELTA = {
        "N":(+1,0),"NE":(+1,+1),"E":(0,+1),"SE":(-1,+1),
        "S":(-1,0),"SW":(-1,-1),"W":(0,-1),"NW":(+1,-1),
    }
    n_lat = true_m.shape[1]
    n_lon = true_m.shape[2]

    for k_d, (d, ax) in enumerate(zip(DIR_ORDER, axes.ravel())):
        di, dj = DIR_DELTA[d]
        probs_all = []
        labels_all = []

        for i_trip in range(len(trips)):
            k = int(trips[i_trip])
            m_t   = mask[k]
            m_tp1 = true_m[i_trip]
            new_at_tp1 = (m_tp1 == 1) & (m_t == 0)
            fire_pos   = np.argwhere(m_t == 1)

            for (fi, fj) in fire_pos:
                ni, nj = fi + di, fj + dj
                if not (0 <= ni < n_lat and 0 <= nj < n_lon):
                    continue
                prob  = float(sp[i_trip, fi, fj, k_d])
                label = int(new_at_tp1[ni, nj])
                probs_all.append(prob)
                labels_all.append(label)

        if len(labels_all) < 10 or sum(labels_all) < 2:
            ax.set_title(f"{d} (insufficient data)", fontsize=9)
            ax.set_facecolor("#1a1a1a")
            continue

        y_true = np.array(labels_all)
        y_prob = np.array(probs_all)

        prec, rec, threshs = precision_recall_curve(y_true, y_prob)
        # Best F1 threshold
        f1s   = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        best_t_idx = int(np.argmax(f1s))
        best_f1 = f1s[best_t_idx]

        pos_rate = y_true.mean()
        ax.plot(rec, prec, color="#42a5f5", lw=1.8)
        ax.axhline(pos_rate, color="gray", lw=0.8, ls="--", label=f"Baseline ({pos_rate:.2f})")
        ax.scatter([rec[best_t_idx]], [prec[best_t_idx]],
                   color="#ffa726", s=60, zorder=5,
                   label=f"Best F1={best_f1:.2f} @t={threshs[best_t_idx]:.2f}" if best_t_idx < len(threshs) else f"Best F1={best_f1:.2f}")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Recall", fontsize=8)
        ax.set_ylabel("Precision", fontsize=8)
        ax.set_title(f"Direction {d}  (n={len(y_true):,}, pos={y_true.sum()})", fontsize=8)
        ax.set_facecolor("#1a1a1a")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.2, color="gray")

    fig.tight_layout()
    savefig(fig, "spread_metrics", "viz12_pr_curves.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-13  Reliability (calibration) diagram
# ══════════════════════════════════════════════════════════════════════════════

def viz_13_calibration(data):
    log.info("\n[VIZ-13] Reliability (calibration) diagram")
    trips  = data["trips"]
    true_m = data["true_mask"]
    sp     = data["spread_probs"]
    mask   = data["mask"]

    DIR_DELTA = {
        "N":(+1,0),"NE":(+1,+1),"E":(0,+1),"SE":(-1,+1),
        "S":(-1,0),"SW":(-1,-1),"W":(0,-1),"NW":(+1,-1),
    }
    n_lat = true_m.shape[1]
    n_lon = true_m.shape[2]
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("FIRA v3 — Reliability (Calibration) Diagram — 8 Directions",
                 fontsize=11, fontweight="bold")

    for k_d, (d, ax) in enumerate(zip(DIR_ORDER, axes.ravel())):
        di, dj = DIR_DELTA[d]
        probs_all, labels_all = [], []

        for i_trip in range(len(trips)):
            k = int(trips[i_trip])
            m_t   = mask[k]
            m_tp1 = true_m[i_trip]
            new_at_tp1 = (m_tp1 == 1) & (m_t == 0)
            fire_pos = np.argwhere(m_t == 1)
            for (fi, fj) in fire_pos:
                ni, nj = fi + di, fj + dj
                if 0 <= ni < n_lat and 0 <= nj < n_lon:
                    probs_all.append(float(sp[i_trip, fi, fj, k_d]))
                    labels_all.append(int(new_at_tp1[ni, nj]))

        if len(labels_all) < 20:
            ax.set_title(f"{d} (insufficient)", fontsize=9)
            ax.set_facecolor("#1a1a1a")
            continue

        y_prob = np.array(probs_all)
        y_true = np.array(labels_all)

        frac_pos   = np.zeros(n_bins)
        mean_pred  = np.zeros(n_bins)
        counts     = np.zeros(n_bins, dtype=int)

        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b+1]
            idx = (y_prob >= lo) & (y_prob < hi)
            if idx.sum() > 0:
                frac_pos[b]  = y_true[idx].mean()
                mean_pred[b] = y_prob[idx].mean()
                counts[b]    = idx.sum()

        valid = counts > 0
        ax.plot([0, 1], [0, 1], "c--", lw=1.2, label="Perfect calibration")
        ax.plot(mean_pred[valid], frac_pos[valid], "o-",
                color="#ffa726", lw=1.5, ms=5, label="Model")
        # Shaded bar for counts
        for b in range(n_bins):
            if counts[b] > 0:
                ax.fill_between([bin_edges[b], bin_edges[b+1]],
                                0, frac_pos[b],
                                alpha=0.08, color="#42a5f5")

        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted prob", fontsize=8)
        ax.set_ylabel("Fraction positives", fontsize=8)
        ax.set_title(f"Direction {d}", fontsize=9)
        ax.set_facecolor("#1a1a1a")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2, color="gray")

    fig.tight_layout()
    savefig(fig, "spread_metrics", "viz13_calibration.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-14  Timestamp leaderboard CSV + top-10 mini gallery
# ══════════════════════════════════════════════════════════════════════════════

def viz_14_leaderboard(data, f1s, maes):
    log.info("\n[VIZ-14] Timestamp leaderboard + top-10 gallery")
    trips   = data["trips"]
    ist_arr = data["ist_arr"]
    sf      = data["sf"]
    meta    = data["meta"]
    pred_m  = data["pred_mask"]
    true_m  = data["true_mask"]

    rows = []
    for i, k_trip in enumerate(trips):
        k = int(k_trip)
        y_p = pred_m[i].ravel()
        y_t = true_m[i].ravel()
        tp  = int(((y_p == 1) & (y_t == 1)).sum())
        fp  = int(((y_p == 1) & (y_t == 0)).sum())
        fn  = int(((y_p == 0) & (y_t == 1)).sum())
        rows.append(dict(
            rank     = i,
            triplet_k= k,
            ist_time = str(ist_arr[k])[:16],
            season   = "OCT_NOV" if sf[k] == 1 else "APR_MAY",
            f1       = round(f1s[i], 4),
            precision= round(tp / max(tp+fp, 1), 4),
            recall   = round(tp / max(tp+fn, 1), 4),
            tp=tp, fp=fp, fn=fn,
            frp_pred_max = round(float(data["pred_frp"][i].max()), 2),
            frp_true_max = round(float(data["true_frp"][i].max()), 2),
            frp_mae  = round(float(maes[i]), 2) if not np.isnan(maes[i]) else None,
        ))

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    csv_path = os.path.join(VIZ_DIR, "temporal_analysis", "timestamp_leaderboard.csv")
    df.to_csv(csv_path, index=False)
    log.info(f"  Leaderboard saved → {os.path.relpath(csv_path, BASE_DIR)}")
    log.info(f"\n  TOP 10 TIMESTAMPS (by spread F1):")
    log.info(f"  {'IST':20s} {'Season':9s} {'F1':>7} {'Prec':>7} {'Rec':>7} {'TP':>5} {'FP':>5} {'FN':>5}")
    log.info("  " + "─" * 70)
    for _, row in df.head(10).iterrows():
        log.info(f"  {row['ist_time']:20s} {row['season']:9s} "
                 f"{row['f1']:7.4f} {row['precision']:7.4f} {row['recall']:7.4f} "
                 f"{int(row['tp']):5d} {int(row['fp']):5d} {int(row['fn']):5d}")

    # Mini gallery (top 10)
    top10 = df.head(10)
    lats, lons = data["lats"], data["lons"]
    ext = ax_extent(lats, lons)
    mask = data["mask"]
    trips_arr = list(trips)

    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    fig.suptitle("FIRA v3 — Top-10 Prediction Gallery (by F1)", fontsize=11, fontweight="bold")

    for plot_i, (_, row) in enumerate(top10.iterrows()):
        ax = axes.ravel()[plot_i]
        trip_i = int(row["rank"])
        err_rgb = make_error_rgb(pred_m[trip_i], true_m[trip_i])
        ax.imshow(np.flipud(err_rgb), extent=ext, origin="upper",
                  aspect="auto", interpolation="nearest")
        ax.set_title(f"#{plot_i+1}  F1={row['f1']:.3f}\n{row['ist_time'][:13]}",
                     fontsize=7.5, pad=2)
        ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout()
    savefig(fig, "temporal_analysis", "viz14_top10_gallery.png")


# ══════════════════════════════════════════════════════════════════════════════
# VIZ-BONUS  Spread probability heatmap (aggregated)
# ══════════════════════════════════════════════════════════════════════════════

def viz_bonus_spread_heatmap(data, gadm_gdf, f1s):
    log.info("\n[VIZ-BONUS] Spread probability heatmap")
    lats, lons = data["lats"], data["lons"]
    ext = ax_extent(lats, lons)
    best_idx = int(np.argmax(f1s))
    k    = int(data["trips"][best_idx])
    ist  = str(data["ist_arr"][k])[:16]
    sp   = data["spread_probs"][best_idx]   # [nlat, nlon, 8]

    spread_strength = sp.sum(axis=2)         # 0–8
    max_prob        = sp.max(axis=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"FIRA v3 — Spread Probability Heatmap  |  {ist} IST",
                 fontsize=11, fontweight="bold")

    for ax, arr, title, cmap, vmin, vmax in [
        (axes[0], spread_strength, "Spread Strength (sum of 8 dir probs)", plt.cm.YlOrRd, 0, 8),
        (axes[1], max_prob,        "Max Directional Spread Probability",    plt.cm.hot,    0, 1),
    ]:
        masked = np.ma.masked_where(data["mask"][k] == 0, arr)
        im = ax.imshow(np.flipud(masked), extent=ext, origin="upper",
                       cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Longitude", fontsize=8)
        ax.set_ylabel("Latitude", fontsize=8)
        ax.set_facecolor("#0d1117")
        add_state_boundary(ax, gadm_gdf)

    fig.tight_layout()
    savefig(fig, "spread_metrics", "viz_bonus_spread_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 70)
    log.info("FIRA v3 — STEP 9: VISUALIZATION MODULE")
    log.info("=" * 70)

    # ── Load all data ──────────────────────────────────────────────────────
    data = load_all()

    # ── GADM shapefile ────────────────────────────────────────────────────
    gadm_gdf = load_gadm(BASE_DIR)

    # ── Per-triplet metrics ───────────────────────────────────────────────
    f1s, maes = per_triplet_metrics(
        data["pred_mask"], data["true_mask"],
        data["pred_frp"],  data["true_frp"]
    )
    log.info(f"\nPer-triplet spread F1:  mean={f1s.mean():.4f}  "
             f"max={f1s.max():.4f}  min={f1s.min():.4f}")
    log.info(f"Per-triplet FRP  MAE:  mean={np.nanmean(maes):.2f} MW  "
             f"(n_valid={int(np.isfinite(maes).sum())})")

    # ── Run all visualizations ────────────────────────────────────────────
    viz_01_best_overlay(data, f1s, gadm_gdf, top_n=3)
    viz_02_paper_style_panel(data, f1s, top_n=2)
    viz_03_pixel_neighbourhood(data, f1s)
    viz_04_spread_rose(data, f1s)
    viz_05_gadm_fire_maps(data, f1s, gadm_gdf)
    viz_06_frp_scatter(data)
    viz_07_frp_distribution(data)
    viz_08_temporal_fire_count(data)
    viz_09_monthly_metrics(data)
    viz_10_spatial_error_heatmap(data, gadm_gdf)
    viz_11_feature_importance()
    viz_12_pr_curves(data)
    viz_13_calibration(data)
    viz_14_leaderboard(data, f1s, maes)
    viz_bonus_spread_heatmap(data, gadm_gdf, f1s)

    log.info("\n" + "=" * 70)
    log.info("VISUALIZATION SUMMARY")
    log.info(f"  Output directory: {VIZ_DIR}")
    for subdir in DIRS_VIZ:
        files = os.listdir(os.path.join(VIZ_DIR, subdir))
        png_count = sum(1 for f in files if f.endswith(".png"))
        csv_count = sum(1 for f in files if f.endswith(".csv"))
        log.info(f"  {subdir:25s}: {png_count} PNG, {csv_count} CSV")
    log.info("Step 9 complete ✓")
    log.info("=" * 70)


if __name__ == "__main__":
    main()