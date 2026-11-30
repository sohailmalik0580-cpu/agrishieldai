"""Train lightweight Fire+Weather Smoke model bundle for real-time predictions when CAMS AQ is unavailable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from build_features import ELEVATED_PM25_THRESHOLD
from build_features_pakistan import PAKISTAN_FEATURE_GROUPS
from train import (
    RANDOM_STATE,
    TEST_SIZE,
    UNCERTAIN_HIGH,
    UNCERTAIN_LOW,
    apply_platt_calibration,
    classify_metrics,
    regression_metrics,
)
from train_pakistan import (
    fit_pak_platt_calibrator,
    make_pak_xgb_classifier,
    make_pak_xgb_regressor,
)
from sklearn.model_selection import train_test_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fire+Weather Smoke fallback bundle.")
    parser.add_argument("--dataset", type=Path, default=Path("data/pakistan_modeling_dataset.csv"))
    parser.add_argument(
        "--bundle-out",
        type=Path,
        default=Path("models/agrishield_smoke_fire_weather_bundle.joblib"),
    )
    args = parser.parse_args()

    features = PAKISTAN_FEATURE_GROUPS["fire"] + PAKISTAN_FEATURE_GROUPS["weather"]
    df = pd.read_csv(args.dataset)
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["target_elevated_risk"],
        random_state=RANDOM_STATE,
    )

    X_tr, X_te = train_df[features], test_df[features]
    y_cls_tr = train_df["target_elevated_risk"].to_numpy(dtype=int)
    y_cls_te = test_df["target_elevated_risk"].to_numpy(dtype=int)
    y_reg_tr = train_df["target_pm25_next1d"].to_numpy(dtype=float)
    y_reg_te = test_df["target_pm25_next1d"].to_numpy(dtype=float)

    platt_cal = fit_pak_platt_calibrator(X_tr, y_cls_tr)
    xgb_clf = make_pak_xgb_classifier()
    xgb_clf.fit(X_tr, y_cls_tr)
    cal_probs = apply_platt_calibration(platt_cal, xgb_clf.predict_proba(X_te)[:, 1])

    xgb_reg = make_pak_xgb_regressor(objective="reg:squarederror")
    xgb_reg.fit(X_tr, y_reg_tr)
    reg_pred = xgb_reg.predict(X_te)

    q_models = {}
    for label, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
        qm = make_pak_xgb_regressor(objective="reg:quantileerror", quantile_alpha=alpha)
        qm.fit(X_tr, y_reg_tr)
        q_models[label] = qm

    p10 = q_models["p10"].predict(X_te)
    p50 = q_models["p50"].predict(X_te)
    p90 = q_models["p90"].predict(X_te)
    q_stack = np.sort(np.vstack([p10, p50, p90]), axis=0)
    cov_80 = float(np.mean((y_reg_te >= q_stack[0]) & (y_reg_te <= q_stack[2])))

    bundle = {
        "mode": "fire_plus_weather",
        "feature_names": features,
        "elevated_threshold_ug_m3": ELEVATED_PM25_THRESHOLD,
        "uncertain_band": [UNCERTAIN_LOW, UNCERTAIN_HIGH],
        "xgb_classifier": xgb_clf,
        "platt_calibrator": platt_cal,
        "xgb_regressor": xgb_reg,
        "quantile_regressors": q_models,
        "metrics": {
            "classification": classify_metrics(y_cls_te, cal_probs),
            "regression": regression_metrics(y_reg_te, reg_pred),
            "interval_80_coverage": cov_80,
        },
    }
    args.bundle_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.bundle_out)
    print(json.dumps(bundle["metrics"], indent=2))
    print(f"Saved real-time Fire+Weather Smoke bundle to {args.bundle_out}")


if __name__ == "__main__":
    main()
