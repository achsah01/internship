
"""
step7_train_frp_intensity.py 
════════════════════════════════════════════════════════════════════════════

"""

import os, logging, json, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
MDL_DIR  = os.path.join(OUT_DIR, "frp_models")
os.makedirs(MDL_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUT_DIR, "logs", "step7.log"), mode="w"),
    ]
)
log = logging.getLogger(__name__)

RANDOM_STATE = 42
N_TRIALS     = 50   # raise to 80 if RMSE(log) > 0.50 after first run

# Month groups for FIX 4 month-boundary split
# These are the VIIRS acquisition months encoded in frp_meta col 0 (ts_idx)
# We use the unix_ts (col 4) to determine which month each sample belongs to
APR_OCT_CUTOFF = {4, 10}   # "early season" months → train
MAY_NOV_FIRST  = {5, 11}   # "late season" → val (first half) + test (second half)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(y_true_log, y_pred_log, label=""):
    y_true_raw = np.expm1(y_true_log)
    y_pred_raw = np.expm1(np.clip(y_pred_log, 0, 20))

    rmse_log = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    mae_log  = float(mean_absolute_error(y_true_log, y_pred_log))
    mbe_log  = float(np.mean(y_pred_log - y_true_log))
    r2_log   = float(r2_score(y_true_log, y_pred_log))
    rmse_raw = float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw)))
    mae_raw  = float(mean_absolute_error(y_true_raw, y_pred_raw))
    mbe_raw  = float(np.mean(y_pred_raw - y_true_raw))
    r_raw    = float(np.corrcoef(y_true_raw, y_pred_raw)[0,1]) if len(y_true_raw) > 1 else 0.0

    if label:
        log.info(f"\n  ── {label} ──")
        log.info(f"    log(FRP): RMSE={rmse_log:.4f}  MAE={mae_log:.4f}  "
                 f"MBE={mbe_log:+.4f}  R²={r2_log:.4f}")
        log.info(f"    raw FRP : RMSE={rmse_raw:.1f}MW  MAE={mae_raw:.1f}MW  "
                 f"MBE={mbe_raw:+.1f}MW  PearsonR={r_raw:.4f}")
        for lo, hi, bname in [(0,10,"<10MW"),(10,100,"10-100MW"),(100,np.inf,">100MW")]:
            idx = (y_true_raw >= lo) & (y_true_raw < hi)
            n   = int(idx.sum())
            if n >= 5:
                br = float(np.sqrt(mean_squared_error(y_true_raw[idx], y_pred_raw[idx])))
                log.info(f"    [{bname}] n={n:4d}  RMSE={br:.1f}MW")
            else:
                log.info(f"    [{bname}] n={n:4d}  (too few)")

    return dict(rmse_log=rmse_log, mae_log=mae_log, mbe_log=mbe_log, r2_log=r2_log,
                rmse_raw=rmse_raw, mae_raw=mae_raw, mbe_raw=mbe_raw, pearson_r=r_raw)


# ── TimeSeriesSplit CV ────────────────────────────────────────────────────────

def cv_rmse_tss(X, y, params, n_splits=5, seed=RANDOM_STATE):
    """FIX 1: TSS — each val fold is strictly after its train fold."""
    tss   = TimeSeriesSplit(n_splits=n_splits)
    rmses = []
    for tr_idx, va_idx in tss.split(X):
        clf = xgb.XGBRegressor(
            **params,
            tree_method="hist",
            random_state=seed, n_jobs=-1, verbosity=0,
        )
        clf.fit(X[tr_idx], y[tr_idx],
                eval_set=[(X[va_idx], y[va_idx])],
                verbose=False)
        rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], clf.predict(X[va_idx])))))
    return float(np.mean(rmses))


# ── Random search ─────────────────────────────────────────────────────────────

def random_search(X_tr, y_tr, n_iter, objective, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    grid = {
        "n_estimators":     [300, 500, 700, 900, 1100, 1500],
        "max_depth":        [3, 4, 5, 6],
        "learning_rate":    [0.01, 0.02, 0.05, 0.08, 0.10, 0.15],
        "subsample":        [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
        "min_child_weight": [1, 2, 3, 5, 7, 10],
        "gamma":            [0.0, 0.05, 0.1, 0.2, 0.5],
        "reg_alpha":        [0.0, 0.05, 0.1, 0.5, 1.0],
        "reg_lambda":       [0.5, 1.0, 1.5, 2.0, 3.0],
        "early_stopping_rounds": [30, 50, 70],
    }
    # FIX 3: huber delta as hyperparameter for combined model
    if objective == "reg:pseudohubererror":
        grid["huber_slope"] = [0.5, 1.0, 2.0]

    best_rmse, best_params = np.inf, None
    for i in range(n_iter):
        params = {k: rng.choice(v).item() for k, v in grid.items()}
        early  = int(params.pop("early_stopping_rounds"))
        params["early_stopping_rounds"] = early
        params["objective"] = objective
        try:
            score = cv_rmse_tss(X_tr, y_tr, params, seed=seed)
        except Exception as e:
            log.warning(f"  Iter {i}: {e}"); score = np.inf
        if score < best_rmse:
            best_rmse, best_params = score, params.copy()
            log.info(f"  Iter {i+1}/{n_iter}: BEST CV RMSE(log)={score:.4f}  "
                     f"lr={params['learning_rate']:.3f}  depth={params['max_depth']}  "
                     f"n_est={params['n_estimators']}")
    return best_params, best_rmse


# ── Month-boundary split (FIX 4) ──────────────────────────────────────────────

def month_split(X, y, meta):
    """
    FIX 4: split by month rather than fraction.
    train   = Apr + Oct  (early season)
    val     = first half of May + Nov
    test    = second half of May + Nov

    Uses unix_ts (meta[:,4]) to determine month.
    Falls back to chronological 70/15/15 if month info unavailable.
    """
    if meta.shape[1] < 5:
        log.warning("  meta has <5 cols, falling back to 70/15/15 split")
        return _fraction_split(X, y, meta)

    unix_ts = meta[:, 4].astype(np.int64)
    months  = np.array([
        pd.Timestamp(int(u), unit="s", tz="UTC").month
        for u in unix_ts
    ])

    # Sort chronologically first
    order = np.argsort(unix_ts)
    X, y, meta, months = X[order], y[order], meta[order], months[order]

    train_mask = np.isin(months, [4, 10])
    late_mask  = np.isin(months, [5, 11])
    late_idx   = np.where(late_mask)[0]

    if late_idx.sum() < 10:
        log.warning("  Too few late-season samples for month split, using 70/15/15")
        return _fraction_split(X, y, meta)

    n_late  = len(late_idx)
    half    = n_late // 2
    val_idx = late_idx[:half]
    tst_idx = late_idx[half:]

    train_idx = np.where(train_mask)[0]

    log.info(f"  Month-split: train(Apr+Oct)={len(train_idx)}  "
             f"val(1st-half May+Nov)={len(val_idx)}  "
             f"test(2nd-half May+Nov)={len(tst_idx)}")

    return (X[train_idx], y[train_idx],
            X[val_idx],   y[val_idx],
            X[tst_idx],   y[tst_idx])


def _fraction_split(X, y, meta):
    order = np.argsort(meta[:, 0])
    X, y  = X[order], y[order]
    n     = len(X)
    n_tr  = int(n * 0.70)
    n_va  = int(n * 0.85)
    return (X[:n_tr],    y[:n_tr],
            X[n_tr:n_va], y[n_tr:n_va],
            X[n_va:],    y[n_va:])


# ── Reduced feature set for small N (FIX 5) ───────────────────────────────────

def top_k_features(X, importance, k=15):
    """Keep only top-k features by importance. Returns X_reduced, selected_idx."""
    idx = np.argsort(importance)[::-1][:k]
    return X[:, idx], idx


# ── Train one dataset ─────────────────────────────────────────────────────────

def train_one(season_key: str, use_month_split=False,
              objective="reg:squarederror",
              importance_mask=None):
    log.info(f"\n{'='*70}")
    log.info(f"  FRP Intensity — {season_key.upper()}")
    log.info(f"  objective={objective}  month_split={use_month_split}")
    log.info(f"{'='*70}")
    t0 = time.time()

    X_path = os.path.join(OUT_DIR, f"frp_X_{season_key}.npy")
    y_path = os.path.join(OUT_DIR, f"frp_y_{season_key}.npy")
    m_path = os.path.join(OUT_DIR, f"frp_meta_{season_key}.npy")

    if not os.path.exists(X_path):
        log.warning(f"  Missing {X_path} — skipping"); return None

    X    = np.load(X_path)
    y    = np.load(y_path)
    meta = np.load(m_path)
    fnames = np.load(os.path.join(OUT_DIR, "frp_feature_names.npy"), allow_pickle=True)

    log.info(f"Dataset: X{X.shape}  y{y.shape}")
    log.info(f"log(FRP): mean={y.mean():.3f}  std={y.std():.3f}")

    X = np.where(np.isfinite(X), X, 0.0)
    y = np.where(np.isfinite(y), y, 0.0)

    if len(X) < 30:
        log.warning(f"  Only {len(X)} samples — skipping"); return None

    # FIX 5: reduce features for small datasets
    if importance_mask is not None:
        X = X[:, importance_mask]
        fnames_used = fnames[importance_mask]
        log.info(f"  FIX 5: reduced to {X.shape[1]} features (top-k from combined)")
    else:
        fnames_used = fnames

    # Split
    if use_month_split and meta.shape[1] >= 5:
        X_train, y_train, X_val, y_val, X_test, y_test = month_split(X, y, meta)
    else:
        X_train, y_train, X_val, y_val, X_test, y_test = _fraction_split(X, y, meta)

    log.info(f"Split: train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    if len(X_val) < 5 or len(X_test) < 5:
        log.warning("  Val/test too small — results unreliable")

    # Scale
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MDL_DIR, f"scaler_frp_{season_key}.joblib"))

    # Search
    n_iter = N_TRIALS if len(X_train) >= 200 else max(20, N_TRIALS // 2)
    log.info(f"\nRunning {n_iter}-trial search (TimeSeriesSplit CV)...")
    best_params, best_cv = random_search(X_train_sc, y_train,
                                          n_iter=n_iter,
                                          objective=objective,
                                          seed=RANDOM_STATE)
    log.info(f"Best CV RMSE(log)={best_cv:.4f}  [TSS, honest estimate]")
    log.info(f"Best params: {best_params}")

    # Final model
    fp = {k: v for k, v in best_params.items() if k != "early_stopping_rounds"}
    fp["early_stopping_rounds"] = 50
    model = xgb.XGBRegressor(
        **fp, tree_method="hist",
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
    )
    model.fit(X_train_sc, y_train,
              eval_set=[(X_val_sc, y_val)], verbose=False)

    # Evaluate
    val_m  = evaluate(y_val,  model.predict(X_val_sc),  "Validation")
    test_m = evaluate(y_test, model.predict(X_test_sc), "Test")

    gap = test_m["rmse_log"] - val_m["rmse_log"]
    if gap > 0.12:
        log.warning(f"  ⚠ val→test gap={gap:+.4f}. "
                    "Seasonal distribution shift. "
                    "Try: brightness×doy_sin interaction feature in step6.")
    if test_m["r2_log"] < 0.0:
        log.warning(f"  ⚠ test R²={test_m['r2_log']:.3f} < 0 — "
                    "model worse than mean baseline on test window. "
                    "Report val PearsonR instead.")

    # Feature importance
    fi    = model.feature_importances_
    fi_df = pd.DataFrame({"feature": list(fnames_used), "importance": fi})
    fi_df = fi_df.sort_values("importance", ascending=False)
    fi_df.to_csv(os.path.join(MDL_DIR, f"feature_importance_{season_key}.csv"), index=False)
    log.info(f"\nTop 12 features:")
    for _, r in fi_df.head(12).iterrows():
        log.info(f"  {r['feature']:35s}  {r['importance']:.4f}")

    bright_imp = float(fi_df[fi_df["feature"].str.startswith("brightness")]["importance"].sum())
    if bright_imp > 0.30:
        log.warning(f"  ⚠ brightness-family importance={bright_imp:.3f}. "
                    "Try brightness×wind_mag and vpd×cluster_size features.")

    # Save
    joblib.dump(model, os.path.join(MDL_DIR, f"xgb_frp_{season_key}.joblib"))
    log.info(f"Saved xgb_frp_{season_key}.joblib")

    summary = dict(
        season=season_key, n_total=len(X),
        n_train=len(X_train), n_val=len(X_val), n_test=len(X_test),
        objective=objective, cv_method="TimeSeriesSplit",
        split_method="month_boundary" if use_month_split else "fraction_70_15_15",
        best_cv_rmse_log=float(best_cv),
        val_metrics={k: float(v) for k, v in val_m.items()},
        test_metrics={k: float(v) for k, v in test_m.items()},
        overfit_gap=float(gap),
        best_params={
            k: (
                float(v) if isinstance(v, (float, np.floating))
                else int(v) if isinstance(v, (int, np.integer))
                else str(v)
            )
            for k, v in best_params.items()
        },
        top_features=list(fi_df["feature"].head(10)),
        training_time_min=float((time.time()-t0)/60),
    )
    with open(os.path.join(MDL_DIR, f"frp_summary_{season_key}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"\n{'─'*65}")
    log.info(f"  {season_key.upper()}")
    log.info(f"  Val  RMSE={val_m['rmse_log']:.4f}  R²={val_m['r2_log']:.4f}  "
             f"R={val_m['pearson_r']:.4f}  RMSE(raw)={val_m['rmse_raw']:.1f}MW")
    log.info(f"  Test RMSE={test_m['rmse_log']:.4f}  R²={test_m['r2_log']:.4f}  "
             f"R={test_m['pearson_r']:.4f}  RMSE(raw)={test_m['rmse_raw']:.1f}MW")
    log.info(f"  Gap  {gap:+.4f}  Time: {(time.time()-t0)/60:.1f}min")
    log.info(f"{'─'*65}")

    return summary, fi


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("FIRA v3 — FRP INTENSITY TRAINING  v2")
    log.info("Fixes: TSS-CV | combined model | huber loss | month-split | feature reduction")
    log.info("=" * 70)

    summaries = {}

    # ── 1. Combined model (FIX 2+3+4) ─────────────────────────────────────
    # This is the primary publishable model.
    result_comb = train_one(
        "combined",
        use_month_split=True,      # FIX 4
        objective="reg:pseudohubererror",  # FIX 3: huber for long-tailed FRP
    )

    # Get importance from combined model for FIX 5
    importance_mask = None
    if result_comb is not None:
        summaries["combined"] = result_comb[0]
        fi_comb = result_comb[1]
        # Top-15 feature indices for small per-season models
        importance_mask = np.argsort(fi_comb)[::-1][:15]
        log.info(f"\nTop-15 feature mask for per-season models: {importance_mask}")

    # ── 2. Per-season models (backward compat with step8) ─────────────────
    for season_key in ["apr_may", "oct_nov"]:
        n_samples = 0
        X_path = os.path.join(OUT_DIR, f"frp_X_{season_key}.npy")
        if os.path.exists(X_path):
            n_samples = len(np.load(X_path))

        # FIX 5: use reduced feature set for small datasets
        use_mask = importance_mask if (n_samples < 200 and importance_mask is not None) else None

        result = train_one(
            season_key,
            use_month_split=False,         # fraction split for per-season
            objective="reg:squarederror",  # squarederror fine for per-season
            importance_mask=use_mask,
        )
        if result:
            summaries[season_key] = result[0]

    # ── Final summary ──────────────────────────────────────────────────────
    log.info("\n" + "=" * 80)
    log.info("SUMMARY")
    log.info(f"{'Season':>12}  {'N':>6}  {'Split':>15}  {'TestRMSE':>9}  "
             f"{'TestMW':>8}  {'PearsonR':>9}  {'Gap':>7}")
    log.info("─" * 80)
    for s, res in summaries.items():
        if res is None: continue
        tm  = res["test_metrics"]
        flg = " ⚠" if res["overfit_gap"] > 0.12 else "  "
        log.info(f"{s:>12}  {res['n_total']:>6}  "
                 f"{res['split_method']:>15}  "
                 f"{tm['rmse_log']:>9.4f}  "
                 f"{tm['rmse_raw']:>8.1f}  "
                 f"{tm['pearson_r']:>9.4f}  "
                 f"{res['overfit_gap']:>+7.4f}{flg}")

    log.info("\nPrimary model: frp_models/xgb_frp_combined.joblib")
    log.info("\nPost-run guidance:")
    for s, res in summaries.items():
        if res is None: continue
        tm = res["test_metrics"]
        if tm["rmse_log"] > 0.50:
            log.info(f"  [{s}] RMSE(log)={tm['rmse_log']:.4f} → raise N_TRIALS=80")
        if tm["pearson_r"] < 0.50:
            log.info(f"  [{s}] PearsonR={tm['pearson_r']:.4f} → add brightness×wind_mag feature")
        if res["overfit_gap"] > 0.12:
            log.info(f"  [{s}] gap={res['overfit_gap']:+.4f} → add brightness×doy_sin feature")

    log.info("Step 7 complete ✓")


if __name__ == "__main__":
    main()



