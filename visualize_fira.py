
"""
visualize_fira.py  
════════════════════════════════════════════════════════════════════════════
Two outputs:
  1. outputs/fire_spread_oct_nov_2025.gif   — ground truth animation
  2. outputs/prediction_overlay.png         — model predictions vs ground truth
     on the single triplet with the most spread events


════════════════════════════════════════════════════════════════════════════
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation, PillowWriter

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = "/home/guest/Documents/fira-2models-xgb/outputs"
MDL_DIR  = os.path.join(OUT_DIR,  "models_oct_nov")


def load_outputs():
    mask    = np.load(os.path.join(OUT_DIR, "mask_aligned.npy"))
    ts_ist  = np.load(os.path.join(OUT_DIR, "ist_aligned.npy"),       allow_pickle=True)
    sf      = np.load(os.path.join(OUT_DIR, "season_aligned.npy"))
    trips   = np.load(os.path.join(OUT_DIR, "valid_triplets.npy"))
    sprd    = np.load(os.path.join(OUT_DIR, "triplet_spread.npy"))
    g       = np.load(os.path.join(OUT_DIR, "grid.npz"))
    lats    = g["lats"].astype(float)
    lons    = g["lons"].astype(float)
    return mask, ts_ist, sf, trips, sprd, lats, lons


# ══════════════════════════════════════════════════════════════════════════
# 1.  GROUND TRUTH ANIMATION
# ══════════════════════════════════════════════════════════════════════════

def make_ground_truth_gif(mask, ts_ist, sf, lats, lons, out_path, max_frames=120):
    """
    Animate fire mask for OCT-NOV frames that have ≥1 fire pixel.
    Saves as GIF.  Capped at max_frames to keep file size reasonable.
    """
    oct_idx = np.where(sf == 1)[0]
    fire_counts = mask[oct_idx].sum(axis=(1, 2))
    active = oct_idx[fire_counts > 0]

    # Sub-sample evenly if too many frames
    if len(active) > max_frames:
        step = len(active) // max_frames
        active = active[::step][:max_frames]

    print(f"[GIF] Animating {len(active)} OCT-NOV frames with fire …")

    # Colour map: 0 = light background, 1 = fire orange
    cmap = ListedColormap(["#F5F0E8", "#E85D04"])

    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#1A1A2E")
    ax.set_facecolor("#1A1A2E")

    ext = [lons[0], lons[-1], lats[0], lats[-1]]
    im  = ax.imshow(mask[active[0]], origin="lower", extent=ext,
                    cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                    aspect="auto")

    title = ax.set_title("", color="white", fontsize=10, pad=8)
    ax.set_xlabel("Longitude", color="#AAAAAA", fontsize=8)
    ax.set_ylabel("Latitude",  color="#AAAAAA", fontsize=8)
    ax.tick_params(colors="#AAAAAA", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")

    # Grid lines for Punjab-Haryana orientation
    ax.set_xticks(np.arange(74, 78.5, 1))
    ax.set_yticks(np.arange(27, 33.5, 1))
    ax.grid(True, color="#333355", linewidth=0.4, alpha=0.6)

    # Legend patches
    no_fire_patch = mpatches.Patch(color="#F5F0E8", label="No fire")
    fire_patch    = mpatches.Patch(color="#E85D04", label="Active fire")
    ax.legend(handles=[no_fire_patch, fire_patch], loc="upper right",
              fontsize=7, framealpha=0.3, labelcolor="white",
              facecolor="#1A1A2E", edgecolor="#555555")

    # Frame counter
    counter = ax.text(0.02, 0.02, "", transform=ax.transAxes,
                      color="#AAAAAA", fontsize=7, ha="left", va="bottom")

    def update(frame_i):
        t = active[frame_i]
        im.set_data(mask[t])
        n_fire = int(mask[t].sum())
        label  = str(ts_ist[t]) if t < len(ts_ist) else f"frame {t}"
        title.set_text(f"OCT-NOV 2025  |  {label}  |  {n_fire} fire cells")
        counter.set_text(f"{frame_i+1}/{len(active)}")
        return im, title, counter

    ani = FuncAnimation(fig, update, frames=len(active),
                        interval=200, blit=True)
    ani.save(out_path, writer=PillowWriter(fps=5))
    plt.close(fig)
    print(f"[GIF] Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════
# 2.  PREDICTION OVERLAY (single best triplet)
# ══════════════════════════════════════════════════════════════════════════

DIR_ORDER = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIRS = {
    "N":  (+1,  0), "NE": (+1, +1), "E":  ( 0, +1), "SE": (-1, +1),
    "S":  (-1,  0), "SW": (-1, -1), "W":  ( 0, -1), "NW": (+1, -1),
}


def try_load_models():
    try:
        import joblib
        models = {}
        thresh = np.load(os.path.join(MDL_DIR, "thresholds_oct_nov.npy"))
        for k, d in enumerate(DIR_ORDER):
            p = os.path.join(MDL_DIR, f"xgb_{d}.joblib")
            if os.path.exists(p):
                models[d] = (joblib.load(p), float(thresh[k]))
        if models:
            print(f"[Models] Loaded {len(models)}/8 directional models")
        return models if models else None
    except Exception as e:
        print(f"[Models] Could not load: {e}")
        return None


DIR_DELTA = {
    "N": (+1,  0), "NE": (+1, +1), "E":  ( 0, +1), "SE": (-1, +1),
    "S": (-1,  0), "SW": (-1, -1), "W":  ( 0, -1), "NW": (+1, -1),
}


def _build_rich_features_for_triplet(k, mask, era5, era5_vn,
                                      X_base, meta_arr, season_flags,
                                      n_lat, n_lon):
    """
    Reconstruct the same rich feature vector that step5b used, for every
    fire cell belonging to triplet k.  This ensures the vector width matches
    whatever the scaler was fitted on.

    Returns
    -------
    X_rich  : float32 array [n_cells, n_rich_feat]
    rows_ij : int32   array [n_cells, 2]   — (row, col) per cell
    """
    era5_vars = list(era5_vn)

    def _era5_idx(name):
        return era5_vars.index(name) if name in era5_vars else None

    wind_u_idx = _era5_idx("u10")
    wind_v_idx = _era5_idx("v10")
    rh_idx     = _era5_idx("rh")
    vpd_idx    = _era5_idx("vpd")
    swvl1_idx  = _era5_idx("swvl1")

    triplet_rows = np.where(meta_arr[:, 0] == k)[0]
    if len(triplet_rows) == 0:
        return None, None

    X_base_trip = X_base[triplet_rows]
    rows_ij     = meta_arr[triplet_rows, 1:3]   # (row, col)

    extra_list = []
    for s_i in range(len(triplet_rows)):
        ts_k = int(meta_arr[triplet_rows[s_i], 0])
        row  = int(rows_ij[s_i, 0])
        col  = int(rows_ij[s_i, 1])
        feats = []

        # ── 3×3 neighbourhood at T and T-1 (18 features) ──────────────────
        for lag in [0, -1]:
            t_k = ts_k + lag
            m = (mask[t_k] if 0 <= t_k < len(mask)
                 else np.zeros((n_lat, n_lon), dtype=np.uint8))
            r0, r1 = max(0, row-1), min(n_lat, row+2)
            c0, c1 = max(0, col-1), min(n_lon, col+2)
            patch  = m[r0:r1, c0:c1].astype(np.float32)
            pad    = np.zeros(9, dtype=np.float32)
            pad[:patch.size] = patch.ravel()
            feats.extend(pad.tolist())

        # ── 5×5 fire density (1) ───────────────────────────────────────────
        r0_5, r1_5 = max(0, row-2), min(n_lat, row+3)
        c0_5, c1_5 = max(0, col-2), min(n_lon, col+3)
        big = mask[ts_k][r0_5:r1_5, c0_5:c1_5].astype(float)
        feats.append(float(big.sum() / max(big.size, 1)))

        # ── Wind alignment per direction (8) ──────────────────────────────
        if wind_u_idx is not None and wind_v_idx is not None:
            u = float(era5[ts_k, wind_u_idx, row, col])
            v = float(era5[ts_k, wind_v_idx, row, col])
            for dname in DIR_ORDER:
                di, dj = DIR_DELTA[dname]
                d_len  = max((di**2 + dj**2)**0.5, 1e-6)
                feats.append(float((u * dj + v * di) / d_len))
        else:
            feats.extend([0.0] * 8)

        # ── Neighbour ERA5 per direction (8 dirs × 4 vars = 32) ───────────
        for dname in DIR_ORDER:
            di, dj = DIR_DELTA[dname]
            ni, nj = row + di, col + dj
            if 0 <= ni < n_lat and 0 <= nj < n_lon:
                for idx_var in [wind_u_idx, wind_v_idx, vpd_idx, rh_idx]:
                    feats.append(
                        float(era5[ts_k, idx_var, ni, nj])
                        if idx_var is not None else 0.0
                    )
            else:
                feats.extend([0.0] * 4)

        # ── Soil moisture (1) ──────────────────────────────────────────────
        feats.append(
            float(era5[ts_k, swvl1_idx, row, col])
            if swvl1_idx is not None else 0.0
        )

        # ── Log cluster size (1) ───────────────────────────────────────────
        feats.append(float(np.log1p(mask[ts_k].sum())))

        # ── Perimeter score (1) ────────────────────────────────────────────
        nbr_nonfire = sum(
            1 for di in [-1, 0, 1] for dj in [-1, 0, 1]
            if not (di == 0 and dj == 0)
            and 0 <= row+di < n_lat and 0 <= col+dj < n_lon
            and mask[ts_k][row+di, col+dj] == 0
        )
        feats.append(nbr_nonfire / 8.0)

        extra_list.append(feats)

    extra_arr = np.array(extra_list, dtype=np.float32)
    X_rich    = np.hstack([X_base_trip, extra_arr]).astype(np.float32)
    return X_rich, rows_ij


def make_prediction_overlay(mask, ts_ist, sf, trips, sprd, lats, lons,
                             era5, era5_vn, models, scaler, out_path):
    """
    For the triplet with most spread events in OCT-NOV show:
      T-1 fire  |  T fire  |  T+1 ground truth  |  T+1 model prediction

    The scaler was fitted on rich features (base + spatial extras).
    We rebuild the same rich feature vector here so dimensions always match.
    """
    # ── Pick best triplet ──────────────────────────────────────────────────
    oct_trip_mask = sf[trips] == 1
    if not oct_trip_mask.any():
        print("[Overlay] No OCT-NOV triplets found — skipping")
        return

    oct_trips = trips[oct_trip_mask]
    oct_sprd  = sprd[oct_trip_mask]
    sorted_indices = np.argsort(oct_sprd)[::-1]

    best_i    = int(sorted_indices[1])
    k         = int(oct_trips[best_i])
    n_spread  = int(oct_sprd[best_i])
    print(f"[Overlay] Best triplet: k={k}  IST={ts_ist[k]}  spread={n_spread} px")
    
    
# # Example array
# best_i = np.array([10, 50, 30, 100, 40])

# # Sort in descending order
# sorted_indices = np.argsort(best_i)[::-1]

# # Extract ranks
# best_idx = sorted_indices[0]      # 3 (value 100)
# second_best_idx = sorted_indices[1] # 1 (value 50)
# third_best_idx = sorted_indices[2]  # 4 (value 40)


    m_tm1 = mask[k-1].astype(np.float32)
    m_t   = mask[k  ].astype(np.float32)
    m_tp1 = mask[k+1].astype(np.float32)
    gt_spread = ((m_tp1 == 1) & (m_t == 0)).astype(np.float32)
    ext = [lons[0], lons[-1], lats[0], lats[-1]]

    # ── Inference with rich features ───────────────────────────────────────
    has_predictions = False
    pred_spread     = np.zeros(mask.shape[1:], dtype=np.float32)

    if models is not None and era5 is not None and scaler is not None:
        try:
            import joblib
            X_base = np.load(os.path.join(OUT_DIR, "X.npy"))
            meta   = np.load(os.path.join(OUT_DIR, "sample_meta.npy"))

            n_lat, n_lon = mask.shape[1], mask.shape[2]
            scaler_n_feat = scaler.n_features_in_   # what the scaler expects

            # Try rich rebuild first
            X_rich, rows_ij = _build_rich_features_for_triplet(
                k, mask, era5, era5_vn, X_base, meta, sf, n_lat, n_lon
            )

            if X_rich is None:
                print(f"  [Overlay] No samples for triplet k={k}")
            else:
                actual_n = X_rich.shape[1]
                print(f"  [Overlay] Rich features: {actual_n}  |  "
                      f"Scaler expects: {scaler_n_feat}")

                # If still mismatched (edge case: different training run),
                # pad or trim to match exactly — with a clear warning
                if actual_n != scaler_n_feat:
                    print(f"  [Overlay] ⚠  Dimension mismatch "
                          f"({actual_n} vs {scaler_n_feat}) — "
                          "padding/trimming to match scaler")
                    if actual_n < scaler_n_feat:
                        pad = np.zeros((len(X_rich),
                                        scaler_n_feat - actual_n),
                                       dtype=np.float32)
                        X_rich = np.hstack([X_rich, pad])
                    else:
                        X_rich = X_rich[:, :scaler_n_feat]

                X_sc = scaler.transform(X_rich)

                dir_preds = np.zeros((len(rows_ij), 8), dtype=np.float32)
                for dk, dname in enumerate(DIR_ORDER):
                    if dname not in models:
                        continue
                    mdl, thr = models[dname]
                    try:
                        probs = mdl.predict_proba(X_sc)[:, 1]
                        dir_preds[:, dk] = (probs >= thr).astype(np.float32)
                    except Exception as e:
                        print(f"    Inference error {dname}: {e}")

                for s_i, (row, col) in enumerate(rows_ij):
                    for dk, dname in enumerate(DIR_ORDER):
                        if dir_preds[s_i, dk] == 1:
                            di, dj = DIRS[dname]
                            ni, nj = int(row)+di, int(col)+dj
                            if 0 <= ni < n_lat and 0 <= nj < n_lon:
                                pred_spread[ni, nj] = 1.0

                has_predictions = True
                n_pred = int(pred_spread.sum())
                tp_px  = int(((pred_spread==1) & (gt_spread==1)).sum())
                fp_px  = int(((pred_spread==1) & (gt_spread==0)).sum())
                fn_px  = int(((pred_spread==0) & (gt_spread==1)).sum())
                prec   = tp_px / max(tp_px + fp_px, 1)
                rec    = tp_px / max(tp_px + fn_px, 1)
                f1     = 2*prec*rec / max(prec+rec, 1e-6)
                print(f"  [Overlay] Predicted: {n_pred} px  "
                      f"TP={tp_px}  FP={fp_px}  FN={fn_px}  "
                      f"P={prec:.2f}  R={rec:.2f}  F1={f1:.2f}")

        except Exception as e:
            print(f"  [Overlay] Inference failed: {e}")
            has_predictions = False

    # ── Plot ────────────────────────────────────────────────────────────────
    # 3 panels when no model; 5 panels when model available
    # (T-1 | T | T+1 GT | Predicted | TP/FP/FN comparison)
    import matplotlib.colors as mcolors

    bg = "white"
    fire_cmap = ListedColormap(["#111827", "#E85D04"])
    gt_cmap   = ListedColormap(["#111827", "#22C55E"])
    pred_cmap = ListedColormap(["#111827", "#F4D03F"])

    n_panels = 5 if has_predictions else 3
    fig, axes = plt.subplots(1, n_panels,
                             figsize=(4.2 * n_panels, 5.2),
                             facecolor=bg)
    if n_panels == 1:
        axes = [axes]

    lbl_tm1 = str(ts_ist[k-1]) if k-1 < len(ts_ist) else f"frame {k-1}"
    lbl_t   = str(ts_ist[k  ]) if k   < len(ts_ist) else f"frame {k}"
    lbl_tp1 = str(ts_ist[k+1]) if k+1 < len(ts_ist) else f"frame {k+1}"

    title_str = (
        f"OCT-NOV 2025  —  Best Spread Triplet  |  {n_spread} new fire pixels\n"
        f"T-1: {lbl_tm1}   →   T: {lbl_t}   →   T+1: {lbl_tp1}"
    )
    fig.suptitle(title_str, color="white", fontsize=9,
                 y=1.02, fontweight="bold")

    def _draw_panel(ax, data, cmap, title, subtitle="", vmax=1):
        ax.set_facecolor(bg)
        ax.imshow(data, origin="lower", extent=ext, cmap=cmap,
                  vmin=0, vmax=vmax, interpolation="nearest", aspect="auto")
        ax.set_title(title, color="white", fontsize=8, pad=5, fontweight="bold")
        if subtitle:
            ax.text(0.5, -0.06, subtitle, transform=ax.transAxes,
                    ha="center", color="#9CA3AF", fontsize=7)
        ax.tick_params(colors="#4B5563", labelsize=6)
        for sp in ax.spines.values():
            sp.set_edgecolor("#374151")
        ax.grid(True, color="#1F2937", linewidth=0.3)
        # Pixel count badge
        n_px = int((data > 0).sum())
        ax.text(0.02, 0.97, f"{n_px} px", transform=ax.transAxes,
                color="#D1D5DB", fontsize=7, va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A",
                          edgecolor="#374151", alpha=0.7))

    _draw_panel(axes[0], m_tm1, fire_cmap,
                "T-1  |  Fire State",
                f"{lbl_tm1}")
    _draw_panel(axes[1], m_t, fire_cmap,
                "T   |  Fire State",
                f"{lbl_t}")
    _draw_panel(axes[2], gt_spread, gt_cmap,
                "T+1  |  Ground Truth Spread",
                f"{lbl_tp1}  —  newly ignited cells only")

    if has_predictions:
        _draw_panel(axes[3], pred_spread, pred_cmap,
                    "T+1  |  Model Prediction",
                    f"XGBoost directional classifiers")

        # Panel 5: TP / FP / FN composite
        # Build an RGB image: TP=green, FP=yellow, FN=red, bg=dark
        tp_mask = ((pred_spread == 1) & (gt_spread == 1))
        fp_mask = ((pred_spread == 1) & (gt_spread == 0))
        fn_mask = ((pred_spread == 0) & (gt_spread == 1))

        h, w = gt_spread.shape
        rgb  = np.zeros((h, w, 3), dtype=np.float32)
        # TP  → green  #22C55E
        rgb[tp_mask] = [0.133, 0.773, 0.369]
        # FP  → yellow #EAB308
        rgb[fp_mask] = [0.918, 0.702, 0.031]
        # FN  → red    #EF4444
        rgb[fn_mask] = [0.937, 0.267, 0.267]

        ax5 = axes[4]
        ax5.set_facecolor(bg)
        ax5.imshow(rgb, origin="lower", extent=ext,
                   interpolation="nearest", aspect="auto")
        ax5.set_title("T+1  |  TP / FP / FN Map", color="white",
                      fontsize=8, pad=5, fontweight="bold")

        tp_n = int(tp_mask.sum())
        fp_n = int(fp_mask.sum())
        fn_n = int(fn_mask.sum())
        prec_v = tp_n / max(tp_n + fp_n, 1)
        rec_v  = tp_n / max(tp_n + fn_n, 1)
        f1_v   = 2 * prec_v * rec_v / max(prec_v + rec_v, 1e-6)

        stats_str = (f"TP={tp_n}  FP={fp_n}  FN={fn_n}\n"
                     f"P={prec_v:.2f}  R={rec_v:.2f}  F1={f1_v:.2f}")
        ax5.text(0.5, -0.06, stats_str, transform=ax5.transAxes,
                 ha="center", color="#9CA3AF", fontsize=7)
        ax5.tick_params(colors="#4B5563", labelsize=6)
        for sp in ax5.spines.values():
            sp.set_edgecolor("#374151")
        ax5.grid(True, color="#1F2937", linewidth=0.3)

        # Legend
        legend_patches = [
            mpatches.Patch(color="#E85D04", label="Active fire (T / T-1)"),
            mpatches.Patch(color="#22C55E", label="True Positive (correct spread)"),
            mpatches.Patch(color="#EAB308", label="False Positive (wrong alarm)"),
            mpatches.Patch(color="#EF4444", label="False Negative (missed spread)"),
        ]
    else:
        legend_patches = [
            mpatches.Patch(color="#E85D04", label="Active fire"),
            mpatches.Patch(color="#22C55E", label="New fire spread (ground truth)"),
        ]

    fig.legend(handles=legend_patches, loc="lower center",
               ncol=len(legend_patches), fontsize=7.5,
               labelcolor="white", facecolor="#0F172A",
               edgecolor="#374151", framealpha=0.9,
               bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Overlay] Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════
# 3.  SUMMARY HEATMAP  (total fire frequency across all OCT-NOV frames)
# ══════════════════════════════════════════════════════════════════════════

def make_frequency_heatmap(mask, sf, lats, lons, out_path):
    """
    How often was each grid cell on fire across all OCT-NOV frames?
    """
    oct_idx    = np.where(sf == 1)[0]
    freq_map   = mask[oct_idx].sum(axis=0).astype(np.float32)
    total_frames = len(oct_idx)
    freq_pct   = 100.0 * freq_map / max(total_frames, 1)

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0D0D1A")
    ax.set_facecolor("#0D0D1A")

    ext = [lons[0], lons[-1], lats[0], lats[-1]]
    im  = ax.imshow(freq_pct, origin="lower", extent=ext,
                    cmap="inferno", vmin=0, interpolation="bilinear",
                    aspect="auto")

    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("% of Oct-Nov frames with fire", color="white", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color="white", labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title(
        f"Fire Frequency — OCT-NOV 2025\n"
        f"{total_frames} frames  |  Punjab-Haryana  |  0.045° grid",
        color="white", fontsize=10
    )
    ax.set_xlabel("Longitude", color="#AAAAAA", fontsize=8)
    ax.set_ylabel("Latitude",  color="#AAAAAA", fontsize=8)
    ax.tick_params(colors="#AAAAAA", labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#444444")
    ax.set_xticks(np.arange(74, 78.5, 0.5))
    ax.set_yticks(np.arange(27, 33.5, 0.5))
    ax.grid(True, color="#222244", linewidth=0.3, alpha=0.5)

    # Annotate hotspot cell
    i_max, j_max = np.unravel_index(np.argmax(freq_pct), freq_pct.shape)
    ax.plot(lons[j_max], lats[i_max], "w+", ms=12, mew=1.5)
    ax.text(lons[j_max] + 0.05, lats[i_max],
            f"hotspot\n{freq_pct[i_max,j_max]:.1f}%",
            color="white", fontsize=7, va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Heatmap] Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("Loading outputs …")
    mask, ts_ist, sf, trips, sprd, lats, lons = load_outputs()

    oct_frames = int((sf == 1).sum())
    oct_fire   = int(mask[sf == 1].sum())
    print(f"OCT-NOV frames : {oct_frames}")
    print(f"OCT-NOV fire px: {oct_fire:,}")
    print(f"Valid triplets  : {len(trips)}")
    print(f"Grid            : {mask.shape[1]} × {mask.shape[2]}")

    # 1. Ground truth animation
    gif_path = os.path.join(OUT_DIR, "fire_spread_oct_nov_2025.gif")
    make_ground_truth_gif(mask, ts_ist, sf, lats, lons, gif_path, max_frames=120)

    # 2. Fire frequency heatmap
    hmap_path = os.path.join(OUT_DIR, "fire_frequency_oct_nov_2025.png")
    make_frequency_heatmap(mask, sf, lats, lons, hmap_path)

    # 3. Prediction overlay (only if models exist)
    models = try_load_models()
    era5, era5_vn, scaler = None, None, None

    if models:
        try:
            import joblib
            era5    = np.load(os.path.join(OUT_DIR, "era5_aligned.npy"))
            era5_vn = np.load(os.path.join(OUT_DIR, "era5_varnames.npy"),
                              allow_pickle=True)
            sc_path = os.path.join(MDL_DIR, "scaler_oct_nov.joblib")
            if os.path.exists(sc_path):
                scaler = joblib.load(sc_path)
            else:
                print("[Models] Scaler not found — predictions won't be scaled correctly")
        except Exception as e:
            print(f"[Models] ERA5/scaler load error: {e}")
            models = None

    ov_path = os.path.join(OUT_DIR, "prediction_overlay.png")
    make_prediction_overlay(mask, ts_ist, sf, trips, sprd, lats, lons,
                            era5, era5_vn, models, scaler, ov_path)

    print("\nDone. Outputs:")
    for p in [gif_path, hmap_path, ov_path]:
        exists = "✓" if os.path.exists(p) else "✗ (skipped)"
        print(f"  {exists}  {p}")


if __name__ == "__main__":
    main()
