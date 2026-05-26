"""Tennis outcome model — walk-forward LGBM+XGB ensemble, isotonic-calibrated.

Predicts P(player_a wins) on the doubled feature matrix. Walk-forward
by calendar year, the final fold becomes the deployed model.

  python -m tennis.models.train       walk-forward + train final
  python -m tennis.models.train --no-train     walk-forward only
"""
from __future__ import annotations
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

DATA = Path(__file__).resolve().parent.parent / "data"
FEATURES = DATA / "features.parquet"
ARTIFACT = DATA / "tennis_model.joblib"
PREDS = DATA / "tennis_oot_preds.parquet"

META = {
    "match_id", "tour", "year", "date", "surface", "round", "series",
    "location", "tournament", "best_of", "player_a", "player_b",
    "perspective_is_winner", "y",
    "odds_a_avg", "odds_b_avg", "odds_a_pin", "odds_b_pin",
    "odds_a_max", "odds_b_max",
}
SEEDS = (13, 42, 101)


def _feature_cols(df):
    return [c for c in df.columns if c not in META]


def _prep(df):
    df = df.copy()
    df["surface_code"] = df["surface"].astype("category").cat.codes
    df["tour_code"] = df["tour"].astype("category").cat.codes
    df["series_code"] = df["series"].astype("category").cat.codes
    df["year_n"] = df["year"]
    return df


def _make_lgbm(seed):
    return LGBMClassifier(
        n_estimators=500, learning_rate=0.02, num_leaves=31,
        min_child_samples=80, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
        n_jobs=-1, verbose=-1,
    )


def _make_xgb(seed):
    return XGBClassifier(
        n_estimators=400, learning_rate=0.025, max_depth=4,
        min_child_weight=8, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=seed, n_jobs=-1,
        eval_metric="logloss", verbosity=0,
    )


def _fit_fold(train, feat_cols):
    train = train.sort_values("date", kind="stable")
    cut = int(len(train) * 0.85)
    fit_part, cal_part = train.iloc[:cut], train.iloc[cut:]
    Xf, yf = fit_part[feat_cols], fit_part["y"]

    clfs = []
    for s in SEEDS:
        m = _make_lgbm(s); m.fit(Xf, yf); clfs.append(m)
        if XGBClassifier is not None:
            xm = _make_xgb(s); xm.fit(Xf, yf); clfs.append(xm)

    def _raw(X):
        return np.mean([m.predict_proba(X)[:, 1] for m in clfs], axis=0)

    iso = None
    if len(cal_part) >= 300:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(_raw(cal_part[feat_cols]), cal_part["y"])
    return {"clfs": clfs, "iso": iso, "feat_cols": feat_cols}


def _predict(bundle, X):
    fc = bundle["feat_cols"]
    raw = np.mean([m.predict_proba(X[fc])[:, 1] for m in bundle["clfs"]],
                  axis=0)
    return bundle["iso"].transform(raw) if bundle["iso"] is not None else raw


def walk_forward(df, min_train: int = 5000):
    df = _prep(df)
    feat_cols = _feature_cols(df)
    years = sorted(df["year"].unique())
    keep = ["match_id", "tour", "year", "date", "surface", "series",
            "player_a", "player_b", "perspective_is_winner", "y",
            "odds_a_avg", "odds_b_avg", "odds_a_pin", "odds_b_pin",
            "odds_a_max", "odds_b_max",
            "mkt_a_avg", "mkt_a_pin", "mkt_a_max"]
    preds = []
    for y in years:
        train = df[df["year"] < y]
        test = df[df["year"] == y]
        if len(train) < min_train or test.empty:
            continue
        bundle = _fit_fold(train, feat_cols)
        out = test[keep].copy()
        out["p_a"] = _predict(bundle, test)
        preds.append(out)
        print(f"  fold {y}: train={len(train):>6} test={len(test):>6} "
              f"feat={len(feat_cols)}", flush=True)
    return (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()), feat_cols


def train_final():
    df = pd.read_parquet(FEATURES)
    df = _prep(df)
    feat_cols = _feature_cols(df)
    print(f"Training final ensemble on {len(df)} rows, "
          f"{len(feat_cols)} features")
    bundle = _fit_fold(df, feat_cols)
    bundle["trained_through"] = df["date"].max()
    joblib.dump(bundle, ARTIFACT)
    print(f"  ensemble models: {len(bundle['clfs'])}")
    print(f"Saved -> {ARTIFACT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-train", action="store_true")
    args = ap.parse_args()

    if LGBMClassifier is None:
        raise SystemExit("lightgbm not installed")
    if not FEATURES.exists():
        raise SystemExit(f"missing {FEATURES} — run features.build first")

    df = pd.read_parquet(FEATURES)
    print(f"Loaded {len(df)} rows, {df['date'].min()}..{df['date'].max()}")
    preds, _ = walk_forward(df)
    if preds.empty:
        raise SystemExit("no OOT predictions")
    preds.to_parquet(PREDS, index=False)
    print(f"OOT preds saved -> {PREDS}  ({len(preds)} rows)")

    if not args.no_train:
        print()
        train_final()


if __name__ == "__main__":
    main()
