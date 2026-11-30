"""Inference helper for AgriShield AI Bahawalpur smoke-risk intelligence."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from train import apply_platt_calibration, assign_risk_tier, compute_treeshap


def predict_rows(bundle_path: Path, input_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run calibrated risk classification, 80% PM2.5 interval, and SHAP explanations."""
    bundle = joblib.load(bundle_path)
    features = bundle["feature_names"]
    X = input_df[features]

    raw_probs = bundle["xgb_classifier"].predict_proba(X)[:, 1]
    cal_probs = apply_platt_calibration(bundle["platt_calibrator"], raw_probs)
    pm25_mse = bundle["xgb_regressor"].predict(X)
    p10 = bundle["quantile_regressors"]["p10"].predict(X)
    p50 = bundle["quantile_regressors"]["p50"].predict(X)
    p90 = bundle["quantile_regressors"]["p90"].predict(X)
    q_stack = np.sort(np.vstack([p10, p50, p90]), axis=0)

    shap_vals = compute_treeshap(bundle["xgb_classifier"], X)
    results = []
    for i in range(len(X)):
        top_idx = np.argsort(np.abs(shap_vals[i]))[::-1][:5]
        drivers = [
            {
                "feature": features[j],
                "value": round(float(X.iloc[i, j]), 3),
                "shap_contribution": round(float(shap_vals[i, j]), 4),
            }
            for j in top_idx
        ]
        results.append(
            {
                "date": str(input_df["date"].iloc[i]) if "date" in input_df.columns else None,
                "elevated_risk_probability": round(float(cal_probs[i]), 4),
                "risk_tier": assign_risk_tier(float(cal_probs[i])),
                "predicted_pm25_ug_m3": round(float(pm25_mse[i]), 2),
                "pm25_interval_80_ug_m3": [
                    round(float(q_stack[0, i]), 2),
                    round(float(q_stack[1, i]), 2),
                    round(float(q_stack[2, i]), 2),
                ],
                "top_drivers": drivers,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score sample dates with AgriShield AI bundle.")
    parser.add_argument("--bundle", type=Path, default=Path("models/agrishield_bahawalpur_bundle.joblib"))
    parser.add_argument("--dataset", type=Path, default=Path("data/bahawalpur_modeling_dataset.csv"))
    parser.add_argument("--date", default=None, help="Optional YYYY-MM-DD date to inspect.")
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    if args.date:
        sample = df[df["date"] == args.date]
        if sample.empty:
            raise SystemExit(f"Date {args.date} not found in {args.dataset}")
    else:
        sample = df.tail(3)

    import json
    print(json.dumps(predict_rows(args.bundle, sample), indent=2))


if __name__ == "__main__":
    main()
