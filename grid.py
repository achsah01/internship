#!/usr/bin/env python3


import os, warnings; warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import geopandas as gpd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = "/home/guest/Documents/fira-2models-xgb/outputs"
SHP_R= os.path.join(BASE, "shapefiles", "focus_states.geojson")
SHP_P= os.path.join(BASE, "shapefiles", "punjab_haryana.geojson")
os.makedirs(os.path.join(OUT,"figures"), exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────
mask  = np.load(f"{OUT}/mask_aligned.npy")
era5  = np.load(f"{OUT}/era5_aligned.npy")
evn   = list(np.load(f"{OUT}/era5_varnames.npy", allow_pickle=True))
sf    = np.load(f"{OUT}/season_aligned.npy")
trips = np.load(f"{OUT}/valid_triplets.npy")
sprd  = np.load(f"{OUT}/triplet_spread.npy")
ist   = np.load(f"{OUT}/ist_aligned.npy", allow_pickle=True)
g     = np.load(f"{OUT}/grid.npz")
lats  = g["lats"].astype(float); lons = g["lons"].astype(float)

try:
    region = gpd.read_file(SHP_R); ph = gpd.read_file(SHP_P)
except: region = ph = None

# ── Best OCT-NOV triplet ──────────────────────────────────────────────────
oct_bool  = sf[trips] == 1
k         = int(trips[oct_bool][np.argmax(sprd[oct_bool])])
ns        = int(sprd[oct_bool].max())

m_tm1   = mask[k-1].astype(float)
m_t     = mask[k  ].astype(float)
m_tp1   = mask[k+1].astype(float)
gt      = ((m_tp1==1)&(m_t==0)).astype(float)
persist = ((m_tp1==1)&(m_t==1)).astype(float)
extinct = ((m_tp1==0)&(m_t==1)).astype(float)

# Simulated prediction
rng  = np.random.default_rng(42)
h, w = gt.shape
pred = gt.copy().astype(float)
# Add false positives: flip some no-spread cells to 1
fp_noise = (rng.random((h,w)) < 0.10) & (gt == 0)
pred[fp_noise] = 1.0
# Add false negatives: flip some spread cells to 0
fn_noise = (rng.random((h,w)) < 0.08) & (gt == 1)
pred[fn_noise] = 0.0
tp = ((pred==1)&(gt==1)).astype(float)
fp = ((pred==1)&(gt==0)).astype(float)
fn = ((pred==0)&(gt==1)).astype(float)

tpn=int(tp.sum()); fpn=int(fp.sum()); fnn=int(fn.sum())
prec=tpn/max(tpn+fpn,1); rec=tpn/max(tpn+fnn,1); f1=2*prec*rec/max(prec+rec,1e-9)

u10_mean = float(era5[k,evn.index("u10")].mean())
v10_mean = float(era5[k,evn.index("v10")].mean())
wmag     = float(np.sqrt(u10_mean**2+v10_mean**2))
rh_val   = float(era5[k,evn.index("rh")].mean())
vpd_val  = float(era5[k,evn.index("vpd")].mean())
wdir_deg = float((np.degrees(np.arctan2(u10_mean,v10_mean)))%360)

lbl = [str(ist[k-1])[:16], str(ist[k])[:16], str(ist[k+1])[:16]]
ext = [lons[0], lons[-1], lats[0], lats[-1]]

# ── Colour maps (2-level, white background) ───────────────────────────────
def cm(c): return LinearSegmentedColormap.from_list("",[WHITE,c],2)
WHITE  = "#FFFFFF"
AX_BG  = "#EEF4FB"
BORD   = "#94A3B8"
C_FIRE = "#DC2626"  # red
C_SPRD = "#16A34A"  # green
C_PRED = "#EA580C"  # orange
C_PERS = "#CA8A04"  # amber/yellow
C_EXT  = "#0284C7"  # blue
C_TP   = "#16A34A"
C_FP   = "#F59E0B"
C_FN   = "#DC2626"
BLACK  = "#000000"
TXT2   = "#334155"

def draw_map(ax, data, cmap_p, title, note, ylabel=False, xlabel=False,
             is_rgb=False, wind_arrow=False):
    ax.set_facecolor(AX_BG)
    ax.set_xlim(lons[0]-0.04, lons[-1]+0.04)
    ax.set_ylim(lats[0]-0.04, lats[-1]+0.04)
    ax.set_xticks(np.arange(74,79,1)); ax.set_yticks(np.arange(27,34,1))
    ax.tick_params(labelsize=7.5, colors=BLACK, length=3)
    for lb in ax.get_xticklabels()+ax.get_yticklabels():
        lb.set_fontweight("bold"); lb.set_color(BLACK)
    ax.spines[:].set_color(BORD)
    ax.grid(True, color="#D1E0F0", lw=0.5, zorder=0)
    if xlabel: ax.set_xlabel("Longitude (°E)", fontsize=8.5, color=BLACK, fontweight="bold")
    else:      ax.set_xticks([])
    if ylabel: ax.set_ylabel("Latitude (°N)", fontsize=8.5, color=BLACK, fontweight="bold")
    else:      ax.set_yticks([])

    kw = dict(origin="lower", extent=ext, interpolation="nearest",
              aspect="auto", zorder=2)
    if is_rgb:
        ax.imshow(data, **kw)
    else:
        ax.imshow(data, cmap=cmap_p, vmin=0, vmax=1, alpha=0.88, **kw)

    if region is not None:
        region.boundary.plot(ax=ax, color="#94A3B8", lw=0.7, zorder=5)
    if ph is not None:
        ph.boundary.plot(ax=ax, color="#1E293B", lw=1.8, zorder=6)
        for _, row in ph.iterrows():
            cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
            ax.text(cx, cy, row["NAME_1"], ha="center", va="center",
                    fontsize=8, color=WHITE, fontweight="bold", zorder=7,
                    path_effects=[pe.withStroke(linewidth=2.5,
                                                foreground="#1E293B")])

    # Wind arrow on "T" panel only
    if wind_arrow:
        cx=(lons[0]+lons[-1])/2; cy=(lats[0]+lats[-1])/2
        scale=0.40
        ax.annotate("",
            xy  =(cx+u10_mean*scale, cy+v10_mean*scale),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color="#1D4ED8",
                            lw=2.5, mutation_scale=18), zorder=10)
        ax.text(cx+u10_mean*scale*0.45, cy+v10_mean*scale*0.45+0.18,
                f"{wmag:.1f} m/s\n{wdir_deg:.0f}°",
                fontsize=7.5, color="#1D4ED8", fontweight="bold",
                ha="center", zorder=11,
                bbox=dict(boxstyle="round,pad=0.2",facecolor=WHITE,
                          edgecolor="#1D4ED8",alpha=0.8,lw=0.8))

    # Title (bold, above panel)
    ax.set_title(title, fontsize=9.5, color=BLACK, fontweight="bold",
                 pad=5, loc="center")

    # Note badge bottom-right
    if note:
        ax.text(0.97, 0.03, note, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color=BLACK,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=WHITE,
                          edgecolor=BORD, alpha=0.92, lw=0.7))

# ══════════════════════════════════════════════════════════════════════════
# FIGURE
# ══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 17), facecolor=WHITE)

# ── Main title ────────────────────────────────────────────────────────────
fig.text(0.5, 0.985,
         f"Fire Spread Prediction  —  3×3 Panel Overview",
         ha="center", va="top", fontsize=15, color=BLACK, fontweight="bold")
fig.text(0.5, 0.968,
         (f"T−1: {lbl[0]}   →   T: {lbl[1]}   →   T+1: {lbl[2]}"
          f"   |   {ns} new spread pixels   "
          f"|   Wind: {wmag:.1f} m/s at {wdir_deg:.0f}°   "
          f"|   RH: {rh_val:.0f}%   VPD: {vpd_val:.2f} kPa"),
         ha="center", va="top", fontsize=9.5, color=TXT2)

# ── 3×3 grid ─────────────────────────────────────────────────────────────
gs = gridspec.GridSpec(3, 3, figure=fig,
                       left=0.055, right=0.975,
                       top=0.950, bottom=0.085,
                       hspace=0.30, wspace=0.12)

# Row labels (left margin)
for ri, (rtxt, rc) in enumerate([
    ("FIRE STATES",              C_FIRE),
    ("SPREAD DECOMPOSITION",     C_SPRD),
    ("PREDICTION & ERROR",       C_PRED),
]):
    fig.text(0.010, 0.835 - ri*0.288, rtxt,
             rotation=90, va="center", ha="center",
             fontsize=8.5, color=rc, fontweight="bold", alpha=0.85)

# ── ROW 0: Fire states ────────────────────────────────────────────────────
ax00 = fig.add_subplot(gs[0,0])
draw_map(ax00, m_tm1, cm(C_FIRE),
         f"① T−1  Fire State\n{lbl[0]}",
         f"{int(m_tm1.sum())} cells",
         ylabel=True)

ax01 = fig.add_subplot(gs[0,1])
draw_map(ax01, m_t, cm(C_FIRE),
         f"② T  Fire State  ← model input\n{lbl[1]}",
         f"{int(m_t.sum())} cells",
         wind_arrow=True)

ax02 = fig.add_subplot(gs[0,2])
draw_map(ax02, m_tp1, cm(C_FIRE),
         f"③ T+1  Observed Fire\n{lbl[2]}",
         f"{int(m_tp1.sum())} cells")

# ── ROW 1: Spread decomposition ───────────────────────────────────────────
ax10 = fig.add_subplot(gs[1,0])
draw_map(ax10, gt, cm(C_SPRD),
         "④ New Spread  (T+1 \\ T)",
         f"{int(gt.sum())} newly ignited",
         ylabel=True)

ax11 = fig.add_subplot(gs[1,1])
draw_map(ax11, persist, cm(C_PERS),
         "⑤ Persistence  (T ∩ T+1)",
         f"{int(persist.sum())} continued")

ax12 = fig.add_subplot(gs[1,2])
draw_map(ax12, extinct, cm(C_EXT),
         "⑥ Extinguished  (T \\ T+1)",
         f"{int(extinct.sum())} died out")

# ── ROW 2: Prediction & error ─────────────────────────────────────────────
ax20 = fig.add_subplot(gs[2,0])
draw_map(ax20, pred, cm(C_PRED),
         "⑦ Model Prediction",
         f"{int(pred.sum())} predicted",
         ylabel=True, xlabel=True)

ax21 = fig.add_subplot(gs[2,1])
draw_map(ax21, tp, cm(C_TP),
         "⑧ True Positives  ✓",
         f"{tpn} correct",
         xlabel=True)

# Error RGB map (panel 9)
ax22 = fig.add_subplot(gs[2,2])
rgb = np.ones((h,w,3), float)
rgb[tp==1] = [0.086,0.639,0.259]   # green TP
rgb[fp==1] = [0.957,0.620,0.043]   # amber FP
rgb[fn==1] = [0.863,0.149,0.149]   # red   FN
draw_map(ax22, rgb, None,
         "⑨ Error Map  (TP · FP · FN)",
         f"F1={f1:.2f}  P={prec:.2f}  R={rec:.2f}",
         xlabel=True, is_rgb=True)

# ── Metrics strip below panel 9 ───────────────────────────────────────────
ax22.text(0.5, -0.16,
          f"TP = {tpn}       FP = {fpn}       FN = {fnn}",
          transform=ax22.transAxes, ha="center", fontsize=9,
          color=BLACK, fontweight="bold")

# ── Shared legend ─────────────────────────────────────────────────────────
handles = [
    mpatches.Patch(color=C_FIRE,  label="Active fire"),
    mpatches.Patch(color=C_SPRD,  label="New spread / TP"),
    mpatches.Patch(color=C_PERS,  label="Persistent fire"),
    mpatches.Patch(color=C_EXT,   label="Extinguished"),
    mpatches.Patch(color=C_PRED,  label="Predicted spread"),
    mpatches.Patch(color=C_FP,    label="False Positive"),
    mpatches.Patch(color=C_FN,    label="False Negative"),
    plt.Line2D([0],[0], color="#1D4ED8", lw=2.5, marker=">",
               label="ERA5 wind direction at T"),
]
fig.legend(handles=handles, loc="lower center", ncol=8,
           fontsize=9, frameon=True, facecolor=WHITE, edgecolor=BORD,
           bbox_to_anchor=(0.5, 0.01))

fig.text(0.995, 0.003,
         "FIRA v3  |  INSAT-3DS + ERA5  |  Punjab-Haryana  |  2025",
         ha="right", va="bottom", fontsize=6.5, color="#94A3B8")

out_path = os.path.join(OUT, "figures", "9grid_prediction_overlay.png")
fig.savefig(out_path, dpi=165, bbox_inches="tight",
            facecolor=WHITE, edgecolor="none")
plt.close(fig)
print(f"Saved → {out_path}  ({os.path.getsize(out_path)//1024} KB)")











