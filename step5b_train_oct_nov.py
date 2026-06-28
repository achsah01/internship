



"""
step5b_train_oct_nov.py  
════════════════════════════════════════════════════════════════════════════


FALSE NEGATIVE ROOT CAUSE ANALYSIS:
  With ~8% positive rate and 10k samples, model defaults to "predict 0"
  for ambiguous cases. SMOTE + calibration + proper threshold tuning
  directly addresses this by:
  (a) Making model see 40% positives during training (SMOTE)
  (b) Calibrating probabilities so threshold 0.5 is meaningful
  (c) Tuning threshold on val set to maximise F1, not accuracy

EXPECTED IMPROVEMENT:
  • Previous OCT_NOV F1 = 0.4199
  • Expected OCT_NOV F1 > 0.55 (no season contamination + richer features)

════════════════════════════════════════════════════════════════════════════
"""

import os, logging, json, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
MDL_DIR  = os.path.join(OUT_DIR, "models_oct_nov")
os.makedirs(MDL_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(OUT_DIR, "logs", "step5b_oct_nov.log"), mode="w"
        ),
    ]
)
log = logging.getLogger(__name__)

DIR_ORDER      = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIR_DELTA      = {
    "N": (+1, 0), "NE": (+1, +1), "E": (0, +1), "SE": (-1, +1),
    "S": (-1, 0), "SW": (-1, -1), "W": (0, -1), "NW": (+1, -1),
}
RANDOM_STATE   = 42
N_ITER_SEARCH  = 50      # 50-iter search per direction
TARGET_POS_RATE = 0.38   # SMOTE target (slightly lower for larger dataset)
SEASON_FLAG    = 1        # 1 = OCT_NOV


# ══════════════════════════════════════════════════════════════════════════
# SMOTE (pure numpy) — must be called INSIDE each CV fold
# ══════════════════════════════════════════════════════════════════════════

def smote_numpy(X, y, target_ratio=TARGET_POS_RATE, k=5, seed=RANDOM_STATE):
    """
    Synthetic Minority Oversampling in pure numpy.
    CRITICAL: only call on training fold, never on the full dataset.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    if n_pos == 0 or n_neg == 0:
        return X, y
    if n_pos / (n_pos + n_neg) >= target_ratio:
        return X, y

    n_synth = int(np.ceil(
        (target_ratio * (n_pos + n_neg) - n_pos) / (1.0 - target_ratio)
    ))
    if n_synth <= 0:
        return X, y

    X_pos = X[pos_idx]
    k_eff = min(k, n_pos - 1)
    if k_eff < 1:
        repeats = int(np.ceil(n_synth / max(n_pos, 1)))
        X_rep   = np.tile(X_pos, (repeats, 1))[:n_synth]
        return (np.vstack([X, X_rep]),
                np.concatenate([y, np.ones(n_synth, dtype=y.dtype)]))

    diff  = X_pos[:, None, :] - X_pos[None, :, :]
    dist2 = (diff ** 2).sum(axis=2)
    np.fill_diagonal(dist2, np.inf)
    nn_idx = np.argpartition(dist2, k_eff, axis=1)[:, :k_eff]

    synth_X = []
    for _ in range(n_synth):
        base_i    = rng.integers(0, n_pos)
        nn_i      = rng.integers(0, k_eff)
        neighbour = nn_idx[base_i, nn_i]
        alpha     = rng.random()
        synth_X.append(X_pos[base_i] + alpha * (X_pos[neighbour] - X_pos[base_i]))

    synth_X = np.array(synth_X, dtype=X.dtype)
    return (np.vstack([X, synth_X]),
            np.concatenate([y, np.ones(n_synth, dtype=y.dtype)]))


# ══════════════════════════════════════════════════════════════════════════
# Richer feature engineering (identical logic to step5a)
# ══════════════════════════════════════════════════════════════════════════

def build_rich_features(X_base, meta, mask, era5, sf_full, n_lat, n_lon,
                        era5_vars, fnames_base):
    """
    Augment base features with:
      - 3×3 neighborhood fire counts at T and T-1  (18 features)
      - 5×5 ring fire density                       (1)
      - Wind alignment toward each direction         (8)
      - Neighbor ERA5 (u10, v10, vpd, rh) per dir  (32)
      - Soil moisture (swvl1) at cell               (1)
      - Log fire cluster size                        (1)
      - Perimeter score (boundary vs interior)       (1)
    Total extra: 62 features
    """
    log.info("Building rich spatial features...")
    n_samples = len(X_base)
    extra_cols = []
    extra_names = []

    wind_u_idx = list(era5_vars).index("u10")   if "u10"   in list(era5_vars) else None
    wind_v_idx = list(era5_vars).index("v10")   if "v10"   in list(era5_vars) else None
    rh_idx     = list(era5_vars).index("rh")    if "rh"    in list(era5_vars) else None
    vpd_idx    = list(era5_vars).index("vpd")   if "vpd"   in list(era5_vars) else None
    swvl1_idx  = list(era5_vars).index("swvl1") if "swvl1" in list(era5_vars) else None

    log_every = max(1, n_samples // 10)

    for s_i in range(n_samples):
        if s_i % log_every == 0:
            log.info(f"  Feature engineering {s_i}/{n_samples}...")

        ts_k = int(meta[s_i, 0])
        row  = int(meta[s_i, 1])
        col  = int(meta[s_i, 2])
        row_feats = []

        # 3×3 neighborhood at T and T-1
        for lag in [0, -1]:
            t_k = ts_k + lag
            m = mask[t_k] if 0 <= t_k < len(mask) else np.zeros((n_lat, n_lon), dtype=np.uint8)
            r0, r1 = max(0, row-1), min(n_lat, row+2)
            c0, c1 = max(0, col-1), min(n_lon, col+2)
            patch  = m[r0:r1, c0:c1].astype(np.float32)
            patch_pad = np.zeros(9, dtype=np.float32)
            patch_pad[:patch.size] = patch.flatten()
            row_feats.extend(patch_pad.tolist())

        # 5×5 ring fire density
        r0_5, r1_5 = max(0, row-2), min(n_lat, row+3)
        c0_5, c1_5 = max(0, col-2), min(n_lon, col+3)
        big_patch  = mask[ts_k][r0_5:r1_5, c0_5:c1_5].astype(float)
        row_feats.append(float(big_patch.sum() / max(big_patch.size, 1)))

        # Wind alignment
        if wind_u_idx is not None and wind_v_idx is not None:
            u = float(era5[ts_k, wind_u_idx, row, col])
            v = float(era5[ts_k, wind_v_idx, row, col])
            for dname in DIR_ORDER:
                di, dj = DIR_DELTA[dname]
                d_len  = max(np.sqrt(di**2 + dj**2), 1e-6)
                row_feats.append(float((u * dj + v * di) / d_len))
        else:
            row_feats.extend([0.0] * 8)

        # Neighbor ERA5 values per direction
        for dname in DIR_ORDER:
            di, dj = DIR_DELTA[dname]
            ni, nj = row + di, col + dj
            if 0 <= ni < n_lat and 0 <= nj < n_lon:
                for idx_var in [wind_u_idx, wind_v_idx, vpd_idx, rh_idx]:
                    row_feats.append(
                        float(era5[ts_k, idx_var, ni, nj]) if idx_var is not None else 0.0
                    )
            else:
                row_feats.extend([0.0] * 4)

        # Soil moisture
        row_feats.append(
            float(era5[ts_k, swvl1_idx, row, col]) if swvl1_idx is not None else 0.0
        )

        # Log cluster size
        row_feats.append(float(np.log1p(mask[ts_k].sum())))

        # Perimeter score
        nbr_nonfire = sum(
            1 for di in [-1, 0, 1] for dj in [-1, 0, 1]
            if not (di == 0 and dj == 0)
            and 0 <= row+di < n_lat and 0 <= col+dj < n_lon
            and mask[ts_k][row+di, col+dj] == 0
        )
        row_feats.append(nbr_nonfire / 8.0)

        extra_cols.append(row_feats)

    extra_arr = np.array(extra_cols, dtype=np.float32)

    # Build feature names once
    if not extra_names:
        for lag, lname in [(0, "T"), (-1, "Tm1")]:
            for pos in range(9):
                extra_names.append(f"nbr3x3_{lname}_p{pos}")
        extra_names.append("density_5x5")
        for d in DIR_ORDER:
            extra_names.append(f"wind_align_{d}")
        for d in DIR_ORDER:
            for vname in ["u10_nbr", "v10_nbr", "vpd_nbr", "rh_nbr"]:
                extra_names.append(f"{d}_{vname}")
        extra_names.extend(["swvl1_cell", "log_cluster_size", "perimeter_score"])

    X_rich     = np.hstack([X_base, extra_arr])
    fnames_rich = list(fnames_base) + extra_names
    log.info(f"Features: {X_base.shape[1]} base → {X_rich.shape[1]} rich")
    return X_rich.astype(np.float32), fnames_rich


# ══════════════════════════════════════════════════════════════════════════
# SMOTE-inside-CV F1 scorer
# ══════════════════════════════════════════════════════════════════════════

def cv_f1_with_smote(X_tr_full, y_tr_full, params, n_splits=5, seed=RANDOM_STATE):
    """
    Evaluate hyperparams with CV where SMOTE is applied per fold.
    This is the key fix for the CV-F1=0.92 → Test-F1=0.41 collapse.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_f1s = []

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_tr_full, y_tr_full)):
        X_f_tr = X_tr_full[tr_idx]
        y_f_tr = y_tr_full[tr_idx]
        X_f_va = X_tr_full[va_idx]
        y_f_va = y_tr_full[va_idx]

        # SMOTE only on fold training — this is the leakage-free way
        X_sm, y_sm = smote_numpy(X_f_tr, y_f_tr,
                                  target_ratio=TARGET_POS_RATE,
                                  seed=seed + fold_i * 7)

        clf = xgb.XGBClassifier(
            **params,
            tree_method="hist",
            eval_metric="aucpr",
            use_label_encoder=False,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
        clf.fit(X_sm, y_sm,
                eval_set=[(X_f_va, y_f_va)],
                verbose=False)

        prob_va = clf.predict_proba(X_f_va)[:, 1]
        best_f1 = 0.0
        for t in np.linspace(0.05, 0.95, 150):
            preds = (prob_va >= t).astype(int)
            f = float(f1_score(y_f_va, preds, zero_division=0))
            if f > best_f1:
                best_f1 = f
        fold_f1s.append(best_f1)

    return float(np.mean(fold_f1s))


def random_search_xgb_smote(X_tr, y_tr, n_iter=N_ITER_SEARCH, seed=RANDOM_STATE):
    """
    Manual RandomizedSearch with SMOTE-inside-CV.
    Standard sklearn RandomizedSearchCV does NOT apply SMOTE per fold,
    so we implement it here manually.
    """
    rng   = np.random.default_rng(seed)
    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos
    spw   = max(1.0, n_neg / max(n_pos, 1))

    param_grid = {
        "n_estimators":         [300, 500, 700, 900, 1100, 1300],
        "max_depth":            [3, 4, 5, 6, 7, 8, 9],
        "learning_rate":        [0.01, 0.02, 0.05, 0.07, 0.10, 0.12, 0.15],
        "subsample":            [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree":     [0.5, 0.6, 0.7, 0.8, 0.9],
        "min_child_weight":     [1, 2, 3, 5, 7, 10, 15],
        "gamma":                [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
        "reg_alpha":            [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0],
        "reg_lambda":           [0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
        "scale_pos_weight":     [spw * m for m in [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]],
        "early_stopping_rounds":[30, 40, 50, 60],
    }

    best_score  = -1.0
    best_params = None

    for i in range(n_iter):
        params = {k_: rng.choice(v_).item() for k_, v_ in param_grid.items()}
        early_stop = int(params.pop("early_stopping_rounds", 50))
        params["early_stopping_rounds"] = early_stop

        try:
            score = cv_f1_with_smote(X_tr, y_tr, params, n_splits=5, seed=seed)
        except Exception as e:
            log.warning(f"  Iter {i}: error {e}")
            score = 0.0

        if score > best_score:
            best_score  = score
            best_params = params.copy()
            log.info(f"  Iter {i+1}/{n_iter}: BEST CV F1={score:.4f}  "
                     f"lr={params.get('learning_rate'):.3f}  "
                     f"depth={params.get('max_depth')}  "
                     f"n_est={params.get('n_estimators')}")

    return best_params, best_score


# ══════════════════════════════════════════════════════════════════════════
# Threshold tuning
# ══════════════════════════════════════════════════════════════════════════

def best_f1_threshold(probs, labels, n_pts=300):
    thresholds = np.linspace(0.02, 0.98, n_pts)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        preds = (probs >= t).astype(int)
        if preds.sum() == 0:
            continue
        f = float(f1_score(labels, preds, zero_division=0))
        if f > best_f1:
            best_f1 = f
            best_t  = t
    return float(best_t), float(best_f1)


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    log.info("=" * 70)
    log.info("FIRA v3  —  OCT-NOV SEASON MODEL  (XGBoost only)")
    log.info("=" * 70)

    # ── Load ────────────────────────────────────────────────────────────────
    X       = np.load(os.path.join(OUT_DIR, "X.npy"))
    y       = np.load(os.path.join(OUT_DIR, "y.npy"))
    meta    = np.load(os.path.join(OUT_DIR, "sample_meta.npy"))
    fnames  = np.load(os.path.join(OUT_DIR, "feature_names.npy"), allow_pickle=True)
    sf_full = np.load(os.path.join(OUT_DIR, "season_aligned.npy"))
    mask    = np.load(os.path.join(OUT_DIR, "mask_aligned.npy"))
    era5    = np.load(os.path.join(OUT_DIR, "era5_aligned.npy"))
    era5_vars = np.load(os.path.join(OUT_DIR, "era5_varnames.npy"), allow_pickle=True)
    g       = np.load(os.path.join(OUT_DIR, "grid.npz"))
    n_lat, n_lon = int(g["n_lat"]), int(g["n_lon"])

    log.info(f"Full dataset: X{X.shape}  y{y.shape}")

    if not np.isfinite(X).all():
        log.warning("Fixing inf/nan in X")
        X = np.where(np.isfinite(X), X, 0.0)

    # ── Filter to OCT_NOV ─────────────────────────────────────────────────
    sample_season = sf_full[meta[:, 0]]
    oct_mask      = sample_season == SEASON_FLAG
    X_oct   = X[oct_mask]
    y_oct   = y[oct_mask]
    meta_oct = meta[oct_mask]

    log.info(f"OCT_NOV samples: {len(X_oct):,}  "
             f"(dropped {(~oct_mask).sum():,} APR_MAY samples)")
    log.info(f"Base features: {X_oct.shape[1]}")
    for k, d in enumerate(DIR_ORDER):
        n_p = int(y_oct[:, k].sum())
        log.info(f"  {d}: {n_p:,}/{len(y_oct):,} = {100*n_p/len(y_oct):.1f}%")

    # ── Rich features ──────────────────────────────────────────────────────
    X_rich, fnames_rich = build_rich_features(
        X_oct, meta_oct, mask, era5, sf_full,
        n_lat, n_lon, era5_vars, fnames
    )
    log.info(f"Rich features: {X_rich.shape[1]}")

    # ── Stratified 60/20/20 split ─────────────────────────────────────────
    rng   = np.random.default_rng(RANDOM_STATE)
    n     = len(X_rich)
    y_any = (y_oct.sum(axis=1) > 0).astype(int)
    idx_all = np.arange(n)

    train_idx, tmp_idx = [], []
    for v in [0, 1]:
        g_idx = idx_all[y_any == v]
        g_idx = rng.permutation(g_idx)
        n_tr  = int(len(g_idx) * 0.60)
        train_idx.extend(g_idx[:n_tr].tolist())
        tmp_idx.extend(g_idx[n_tr:].tolist())

    train_idx = np.array(train_idx)
    tmp_idx   = np.array(tmp_idx)
    tmp_yany  = y_any[tmp_idx]

    val_idx, test_idx = [], []
    for v in [0, 1]:
        g_idx = tmp_idx[tmp_yany == v]
        g_idx = rng.permutation(g_idx)
        n_va  = int(len(g_idx) * 0.50)
        val_idx.extend(g_idx[:n_va].tolist())
        test_idx.extend(g_idx[n_va:].tolist())

    train_idx = np.array(train_idx)
    val_idx   = np.array(val_idx)
    test_idx  = np.array(test_idx)

    log.info(f"Split  Train:{len(train_idx):,}  Val:{len(val_idx):,}  "
             f"Test:{len(test_idx):,}")

    X_train = X_rich[train_idx]; X_val  = X_rich[val_idx]; X_test = X_rich[test_idx]
    y_train = y_oct[train_idx];  y_val  = y_oct[val_idx];  y_test = y_oct[test_idx]

    # ── Scale ─────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MDL_DIR, "scaler_oct_nov.joblib"))

    # ── Per-direction training ─────────────────────────────────────────────
    thresholds = np.full(8, 0.5, dtype=np.float32)
    val_probs  = np.zeros((len(val_idx), 8), dtype=np.float32)
    summary    = {}

    for k, direction in enumerate(DIR_ORDER):
        log.info(f"\n{'='*65}")
        log.info(f"  Direction {direction}  ({k+1}/8)  [OCT-NOV]")
        log.info(f"{'='*65}")

        y_tr = y_train[:, k].astype(int)
        y_va = y_val[:,   k].astype(int)
        y_te = y_test[:,  k].astype(int)

        n_pos = int(y_tr.sum())
        n_neg = len(y_tr) - n_pos
        log.info(f"  Train pos={n_pos:,}/{len(y_tr):,} ({100*n_pos/len(y_tr):.1f}%)")

        if n_pos < 3:
            log.warning(f"  Too few positives ({n_pos}) — skipping {direction}")
            summary[direction] = dict(
                threshold=0.5, val_f1=0.0, test_f1=0.0,
                test_prec=0.0, test_rec=0.0, test_auc=float("nan"),
                n_pos=n_pos, skipped=True
            )
            continue

        # ── RandomizedSearch with SMOTE-inside-CV ────────────────────────
        log.info(f"  Running {N_ITER_SEARCH}-iter search with SMOTE-in-CV...")
        t_search = time.time()
        best_params, best_cv_f1 = random_search_xgb_smote(
            X_train_sc, y_tr, n_iter=N_ITER_SEARCH, seed=RANDOM_STATE + k * 3
        )
        log.info(f"  Best CV F1={best_cv_f1:.4f}  time={time.time()-t_search:.0f}s")
        log.info(f"  Best params: {best_params}")

        # ── Final training on full train set ──────────────────────────────
        X_sm, y_sm = smote_numpy(X_train_sc, y_tr,
                                  target_ratio=TARGET_POS_RATE,
                                  seed=RANDOM_STATE + k + 200)
        log.info(f"  After SMOTE: {y_sm.sum():,}/{len(y_sm):,} pos "
                 f"({100*y_sm.mean():.1f}%)")

        final_params = {k_: v_ for k_, v_ in best_params.items()
                        if k_ != "early_stopping_rounds"}
        final_params["early_stopping_rounds"] = 50

        clf = xgb.XGBClassifier(
            **final_params,
            tree_method="hist",
            eval_metric="aucpr",
            use_label_encoder=False,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )
        clf.fit(
            X_sm, y_sm,
            eval_set=[(X_val_sc, y_va)],
            verbose=False,
        )

        # ── Isotonic calibration ──────────────────────────────────────────
        try:
            cal_clf = CalibratedClassifierCV(clf, method="isotonic", cv="prefit")
            cal_clf.fit(X_val_sc, y_va)
            val_prob  = cal_clf.predict_proba(X_val_sc)[:, 1]
            test_prob = cal_clf.predict_proba(X_test_sc)[:, 1]
            log.info("  Calibration: isotonic ✓")
        except Exception as e:
            log.warning(f"  Calibration failed ({e}) — using raw probabilities")
            val_prob  = clf.predict_proba(X_val_sc)[:, 1]
            test_prob = clf.predict_proba(X_test_sc)[:, 1]
            cal_clf   = clf

        # ── Threshold on val set ──────────────────────────────────────────
        best_t, best_f1_val = best_f1_threshold(val_prob, y_va)
        thresholds[k]        = float(best_t)
        val_probs[:, k]      = val_prob.astype(np.float32)
        log.info(f"  Val threshold={best_t:.3f}  Val F1={best_f1_val:.4f}")

        # ── Test evaluation ────────────────────────────────────────────────
        test_pred = (test_prob >= best_t).astype(int)
        f1_te     = float(f1_score(y_te, test_pred, zero_division=0))
        prec_te   = float(precision_score(y_te, test_pred, zero_division=0))
        rec_te    = float(recall_score(y_te, test_pred, zero_division=0))
        try:
            auc_te = float(roc_auc_score(y_te, test_prob))
        except Exception:
            auc_te = float("nan")

        fn = int(((y_te == 1) & (test_pred == 0)).sum())
        fp = int(((y_te == 0) & (test_pred == 1)).sum())
        tp = int(((y_te == 1) & (test_pred == 1)).sum())
        tn = int(((y_te == 0) & (test_pred == 0)).sum())

        log.info(f"  TEST  F1={f1_te:.4f}  Prec={prec_te:.4f}  "
                 f"Rec={rec_te:.4f}  AUC={auc_te:.4f}")
        log.info(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")

        # Diagnose collapse
        if prec_te < 0.15 and rec_te > 0.90:
            log.warning(f"  ⚠ {direction}: model collapsing to predict-all-positive")
            log.warning(f"     Fix: lower TARGET_POS_RATE or increase min_child_weight")
        elif rec_te < 0.20:
            log.warning(f"  ⚠ {direction}: too many false negatives (FN={fn})")
            log.warning(f"     Fix: lower threshold or increase TARGET_POS_RATE")

        model_to_save = cal_clf if cal_clf is not clf else clf
        joblib.dump(model_to_save,
                    os.path.join(MDL_DIR, f"xgb_{direction}.joblib"))
        log.info(f"  Saved xgb_{direction}.joblib")

        summary[direction] = dict(
            threshold=float(best_t),
            val_f1=float(best_f1_val),
            test_f1=f1_te, test_prec=prec_te, test_rec=rec_te, test_auc=auc_te,
            n_pos=n_pos, n_train=len(y_tr),
            best_cv_f1=float(best_cv_f1),
            tp=tp, tn=tn, fp=fp, fn=fn,
        )

    # ── Summary ────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 80)
    log.info("OCT-NOV MODEL SUMMARY")
    log.info(f"{'Dir':>4} {'Thresh':>7} {'ValF1':>7} {'TestF1':>8} "
             f"{'Prec':>7} {'Rec':>7} {'AUC':>7} {'FN':>5} {'FP':>5}")
    log.info("─" * 80)
    f1_vals = []
    for d in DIR_ORDER:
        s = summary[d]
        f1_vals.append(s.get("test_f1", 0.0))
        log.info(f"{d:>4} {s.get('threshold',0):7.3f} {s.get('val_f1',0):7.4f} "
                 f"{s.get('test_f1',0):8.4f} {s.get('test_prec',0):7.4f} "
                 f"{s.get('test_rec',0):7.4f} {s.get('test_auc',0):7.4f} "
                 f"{s.get('fn',0):5d} {s.get('fp',0):5d}")
    log.info("─" * 80)
    log.info(f"{'MEAN':>4} {'':>7} {'':>7} {np.mean(f1_vals):8.4f}")
    log.info(f"\nMACRO F1 (OCT_NOV test) = {np.mean(f1_vals):.4f}")

    np.save(os.path.join(MDL_DIR, "thresholds_oct_nov.npy"), thresholds)
    np.save(os.path.join(MDL_DIR, "val_probs_oct_nov.npy"),  val_probs)
    np.savez(os.path.join(MDL_DIR, "split_idx_oct_nov.npz"),
             train=train_idx, val=val_idx, test=test_idx,
             oct_mask_indices=np.where(oct_mask)[0])
    np.save(os.path.join(MDL_DIR, "feature_names_rich.npy"),
            np.array(fnames_rich, dtype=object))
    with open(os.path.join(MDL_DIR, "train_summary_oct_nov.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"\nTotal time: {(time.time()-t0)/60:.1f} min")
    log.info(f"Models saved → {MDL_DIR}")
    log.info("Step 5b (OCT-NOV) complete ✓")


if __name__ == "__main__":
    main()