"""Train All-Pakistan next-day VIIRS vegetation fire-risk model and export lightweight city dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from train import RANDOM_STATE, TEST_SIZE, apply_platt_calibration

PAKISTAN_CITIES: list[dict[str, object]] = [
    {"city": "Lahore", "province": "Punjab", "lat": 31.5204, "lon": 74.3587},
    {"city": "Faisalabad", "province": "Punjab", "lat": 31.4504, "lon": 73.1350},
    {"city": "Multan", "province": "Punjab", "lat": 30.1575, "lon": 71.5249},
    {"city": "Bahawalpur", "province": "Punjab", "lat": 29.3956, "lon": 71.6836},
    {"city": "Gujranwala", "province": "Punjab", "lat": 32.1877, "lon": 74.1945},
    {"city": "Sialkot", "province": "Punjab", "lat": 32.4945, "lon": 74.5229},
    {"city": "Sargodha", "province": "Punjab", "lat": 32.0836, "lon": 72.6711},
    {"city": "Okara", "province": "Punjab", "lat": 30.8090, "lon": 73.4508},
    {"city": "Sahiwal", "province": "Punjab", "lat": 30.6682, "lon": 73.1114},
    {"city": "Rahim Yar Khan", "province": "Punjab", "lat": 28.4212, "lon": 70.2989},
    {"city": "D.G. Khan", "province": "Punjab", "lat": 30.0489, "lon": 70.6455},
    {"city": "Bahawalnagar", "province": "Punjab", "lat": 29.9987, "lon": 73.2536},
    {"city": "Rawalpindi / Islamabad", "province": "ICT / Punjab", "lat": 33.6844, "lon": 73.0479},
    {"city": "Jhelum", "province": "Punjab", "lat": 32.9425, "lon": 73.7257},
    {"city": "Peshawar", "province": "KP", "lat": 34.0151, "lon": 71.5249},
    {"city": "Mardan", "province": "KP", "lat": 34.1986, "lon": 72.0404},
    {"city": "D.I. Khan", "province": "KP", "lat": 31.8320, "lon": 70.9024},
    {"city": "Mingora (Swat)", "province": "KP", "lat": 34.7717, "lon": 72.3602},
    {"city": "Karachi", "province": "Sindh", "lat": 24.8607, "lon": 67.0011},
    {"city": "Hyderabad", "province": "Sindh", "lat": 25.3960, "lon": 68.3578},
    {"city": "Sukkur", "province": "Sindh", "lat": 27.7052, "lon": 68.8574},
    {"city": "Larkana", "province": "Sindh", "lat": 27.5570, "lon": 68.2028},
    {"city": "Nawabshah", "province": "Sindh", "lat": 26.2442, "lon": 68.4100},
    {"city": "Quetta", "province": "Balochistan", "lat": 30.1798, "lon": 66.9750},
    {"city": "Gwadar", "province": "Balochistan", "lat": 25.1264, "lon": 62.3225},
    {"city": "Turbat", "province": "Balochistan", "lat": 26.0028, "lon": 63.0440},
    {"city": "Gilgit", "province": "Gilgit-Baltistan", "lat": 35.9208, "lon": 74.3080},
    {"city": "Skardu", "province": "Gilgit-Baltistan", "lat": 35.2971, "lon": 75.6333},
    {"city": "Muzaffarabad", "province": "AJK", "lat": 34.3700, "lon": 73.4711},
]

FIRE_FEATURES: list[str] = [
    "grid_lat",
    "grid_lon",
    "T2M",
    "RH2M",
    "WS10M",
    "PRECTOTCORR",
    "wind_stagnation_idx",
    "vpd_kpa",
    "temp_delta_1d",
    "rh_delta_1d",
    "rain_3d_sum",
    "wind_3d_mean",
    "temp_3d_mean",
    "doy_sin",
    "doy_cos",
    "local_veg_fire_count",
    "local_static_hotspot_count",
    "local_high_conf_count",
    "local_night_fire_count",
    "local_frp_sum",
    "local_frp_max",
    "local_veg_share",
    "regional_veg_fire_count",
    "regional_frp_sum",
    "local_veg_fire_3d_sum",
    "local_frp_3d_sum",
    "regional_veg_fire_3d_sum",
    "regional_frp_3d_sum",
    "local_veg_fire_7d_sum",
    "regional_frp_7d_sum",
]


def make_fire_xgb() -> xgb.XGBClassifier:
    """Construct regularized histogram XGBoost classifier for next-day fire occurrence."""
    return xgb.XGBClassifier(
        n_estimators=260,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        min_child_weight=10,
        tree_method="hist",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Pakistan fire-risk classifier & export city data.")
    parser.add_argument("--dataset", type=Path, default=Path("data/pakistan_modeling_dataset.csv"))
    parser.add_argument("--bundle-out", type=Path, default=Path("models/agrishield_fire_bundle.joblib"))
    parser.add_argument("--cities-out", type=Path, default=Path("data/pakistan_cities_features.csv"))
    parser.add_argument("--summary-out", type=Path, default=Path("reports/pakistan_fire_evaluation.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.dataset).sort_values(["grid_lat", "grid_lon", "date"]).reset_index(drop=True)
    grp = df.groupby(["grid_lat", "grid_lon"], sort=False)
    df["next_veg_fires"] = grp["local_veg_fire_count"].shift(-1)
    fire_df = df.dropna(subset=["next_veg_fires"]).reset_index(drop=True)
    fire_df["target_fire_next1d"] = (fire_df["next_veg_fires"] >= 1.0).astype(int)

    train_df, test_df = train_test_split(
        fire_df,
        test_size=TEST_SIZE,
        stratify=fire_df["target_fire_next1d"],
        random_state=RANDOM_STATE,
    )
    X_train, X_test = train_df[FIRE_FEATURES], test_df[FIRE_FEATURES]
    y_train = train_df["target_fire_next1d"].to_numpy(dtype=int)
    y_test = test_df["target_fire_next1d"].to_numpy(dtype=int)

    # 5-fold StratifiedKFold Platt probability calibration
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.full(len(y_train), np.nan, dtype=float)
    for tr_idx, va_idx in skf.split(X_train, y_train):
        fold_clf = make_fire_xgb()
        fold_clf.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_probs[va_idx] = fold_clf.predict_proba(X_train.iloc[va_idx])[:, 1]

    from sklearn.linear_model import LogisticRegression
    eps = 1e-6
    clipped = np.clip(oof_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    calibrator = LogisticRegression(random_state=RANDOM_STATE)
    calibrator.fit(logits, y_train)

    fire_clf = make_fire_xgb()
    fire_clf.fit(X_train, y_train)

    raw_probs = fire_clf.predict_proba(X_test)[:, 1]
    cal_probs = apply_platt_calibration(calibrator, raw_probs)
    preds = (cal_probs >= 0.5).astype(int)

    summary = {
        "target": "Next-day VIIRS vegetation fire (>=1 hotspot in grid cell)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "positive_rate": round(float(fire_df["target_fire_next1d"].mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, cal_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, cal_probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_test, cal_probs)), 4),
    }

    args.bundle_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "feature_names": FIRE_FEATURES,
            "xgb_fire_classifier": fire_clf,
            "platt_calibrator": calibrator,
        },
        args.bundle_out,
    )

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_out.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Export lightweight city-filtered feature table for fast Streamlit loading
    city_meta = pd.DataFrame(PAKISTAN_CITIES)
    city_meta["grid_lat"] = np.round(city_meta["lat"] * 2.0) / 2.0
    city_meta["grid_lon"] = np.round(city_meta["lon"] / 0.625) * 0.625
    city_features = city_meta.merge(df.drop(columns=["next_veg_fires"]), on=["grid_lat", "grid_lon"], how="inner")
    city_features = city_features.sort_values(["city", "date"]).reset_index(drop=True)
    args.cities_out.parent.mkdir(parents=True, exist_ok=True)
    city_features.to_csv(args.cities_out, index=False)

    print("Fire model metrics:", json.dumps(summary, indent=2))
    print(f"Saved {len(city_features):,} city-day rows across {city_features['city'].nunique()} cities to {args.cities_out}")


if __name__ == "__main__":
    main()
