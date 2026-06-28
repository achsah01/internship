

"""
step3_alignment.py 
════════════════════════════════════════════════════════════════════════════
Align ERA5 and fire mask on timestamps, fill NaNs, identify valid
consecutive triplets (T-1, T, T+1) for both seasons.

TRIPLET VALIDITY RULES:
  1. gap(T-1 → T) ≤ MAX_GAP_MIN minutes
  2. gap(T → T+1) ≤ MAX_GAP_MIN minutes
  3. fire_mask[T].sum() ≥ MIN_FIRE_T   (at least MIN_FIRE_T active pixels at T)
  4. fire_mask[T+1].sum() ≥ 1          (some fire at T+1 to predict)
  5. At least 1 NEW pixel at T+1 (spread_events ≥ 1)

With 4 months of data: expect ~150-300 valid triplets vs 39 before.

NORMALISATION:
  Z-score per channel computed on full dataset (all 4 months).
  Normalisation stats saved for inference.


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
        logging.FileHandler(os.path.join(BASE_DIR, "outputs", "logs", "step3.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

OUT_DIR = os.path.join(BASE_DIR, "outputs")
MAX_GAP_MIN = 35    # consecutive = gap ≤ 35 minutes
MIN_FIRE_T  = 2     # minimum fire pixels at T (single-pixel fires = noise)
MIN_SPREAD  = 1     # minimum new pixels at T+1


def main():
    era5 = np.load(os.path.join(OUT_DIR, "era5_processed.npy"))
    mask = np.load(os.path.join(OUT_DIR, "fire_mask.npy"))
    ts   = np.load(os.path.join(OUT_DIR, "timestamps.npy"))
    ist  = np.load(os.path.join(OUT_DIR, "timestamps_ist.npy"), allow_pickle=True)
    ist_h= np.load(os.path.join(OUT_DIR, "ist_hours.npy"))
    sf   = np.load(os.path.join(OUT_DIR, "season_flags.npy"))
    vn   = np.load(os.path.join(OUT_DIR, "era5_varnames.npy"), allow_pickle=True)

    n = min(era5.shape[0], mask.shape[0], len(ts))
    era5, mask, ts, ist, ist_h, sf = (
        era5[:n], mask[:n], ts[:n], ist[:n], ist_h[:n], sf[:n]
    )
    log.info(f"ERA5: {era5.shape}  Mask: {mask.shape}  TS: {n}")

    # ── Fill NaN ──────────────────────────────────────────────────────────────
    nan_count = int(np.isnan(era5).sum())
    if nan_count > 0:
        log.info(f"Filling {nan_count:,} NaN values with channel means")
        for ci in range(era5.shape[1]):
            ch = era5[:, ci]
            cm = float(np.nanmean(ch))
            era5[:, ci] = np.where(np.isnan(ch), cm if np.isfinite(cm) else 0.0, ch)
    log.info(f"NaN after fill: {int(np.isnan(era5).sum())}")

    # ── Z-score normalisation per channel ────────────────────────────────────
    log.info("Computing z-score normalisation (all 4 months)...")
    means = era5.mean(axis=(0, 2, 3)).astype(np.float32)   # [n_ch]
    stds  = era5.std( axis=(0, 2, 3)).astype(np.float32)
    stds  = np.where(stds < 1e-8, 1.0, stds)
    era5_norm = ((era5 - means[None, :, None, None]) /
                 stds[None, :, None, None]).astype(np.float32)

    log.info(f"\n{'Channel':22s}  {'Mean':>12}  {'Std':>10}")
    log.info("─" * 50)
    for ci, name in enumerate(vn):
        log.info(f"  {name:22s}  {float(means[ci]):12.4f}  {float(stds[ci]):10.4f}")

    # ── Find valid triplets ───────────────────────────────────────────────────
    gaps = np.diff(ts) / 60    # minutes between consecutive timestamps
    fire_counts = mask.sum(axis=(1,2))

    triplet_indices = []
    spread_counts   = []
    skip_gap = skip_fire = skip_spread = 0

    for k in range(1, n - 1):
        g1 = float(gaps[k - 1])    # T-1 → T
        g2 = float(gaps[k])        # T   → T+1

        if g1 > MAX_GAP_MIN or g2 > MAX_GAP_MIN:
            skip_gap += 1
            continue

        if fire_counts[k] < MIN_FIRE_T or fire_counts[k+1] < 1:
            skip_fire += 1
            continue

        # Count new fire pixels at T+1 (actual spread events)
        new_px = int(((mask[k+1] == 1) & (mask[k] == 0)).sum())
        if new_px < MIN_SPREAD:
            skip_spread += 1
            continue

        triplet_indices.append(k)
        spread_counts.append(new_px)

    log.info(f"\n── Triplet filtering summary ──")
    log.info(f"  Candidate triplets : {n - 2}")
    log.info(f"  Skipped (gap)      : {skip_gap}")
    log.info(f"  Skipped (fire cnt) : {skip_fire}")
    log.info(f"  Skipped (no spread): {skip_spread}")
    log.info(f"  VALID triplets     : {len(triplet_indices)}")

    if not triplet_indices:
        log.error("No valid triplets!")
        log.error("  Try MAX_GAP_MIN=60, MIN_FIRE_T=1, MIN_SPREAD=0")
        return

    # Per-season triplet count
    for flag, name in [(0,"APR_MAY"), (1,"OCT_NOV")]:
        cnt = sum(1 for k in triplet_indices if sf[k] == flag)
        log.info(f"  {name}: {cnt} triplets")

    log.info(f"\nSpread events per triplet: "
             f"min={min(spread_counts)}  max={max(spread_counts)}  "
             f"mean={np.mean(spread_counts):.1f}")

    # Sample log
    dts = pd.to_datetime(ts, unit="s", utc=True)
    log.info("\nSample triplets:")
    for i, k in enumerate(triplet_indices[:8]):
        log.info(f"  [{i:2d}] T-1={ist[k-1]}  T={ist[k]}  T+1={ist[k+1]}  "
                 f"fires@T={fire_counts[k]}  spread={spread_counts[i]}")

    # ── Save aligned arrays ───────────────────────────────────────────────────
    np.save(os.path.join(OUT_DIR, "era5_aligned.npy"),      era5_norm)
    np.save(os.path.join(OUT_DIR, "mask_aligned.npy"),      mask)
    np.save(os.path.join(OUT_DIR, "ts_aligned.npy"),        ts)
    np.save(os.path.join(OUT_DIR, "ist_aligned.npy"),       ist)
    np.save(os.path.join(OUT_DIR, "ist_hours_aligned.npy"), ist_h)
    np.save(os.path.join(OUT_DIR, "season_aligned.npy"),    sf)
    np.savez(os.path.join(OUT_DIR, "era5_norm_stats.npz"),
             means=means, stds=stds, var_names=vn)
    np.save(os.path.join(OUT_DIR, "valid_triplets.npy"),
            np.array(triplet_indices, dtype=np.int32))
    np.save(os.path.join(OUT_DIR, "triplet_spread.npy"),
            np.array(spread_counts, dtype=np.int32))

    log.info("\nSaved all aligned arrays and triplet indices")
    log.info("Step 3 complete ✓")


if __name__ == "__main__":
    main()


