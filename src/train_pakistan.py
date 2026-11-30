"""Train and evaluate All-Pakistan AgriShield AI models across 256 grid cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from build_features import ELEVATED_PM25_THRESHOLD
from build_features_pakistan import PAKISTAN_FEATURE_GROUPS
from train import (
    RANDOM_STATE,
    TEST_SIZE,
    UNCERTAIN_HIGH,
    UNCERTAIN_LOW,
    apply_platt_calibration,
    assign_risk_tier,
    classify_metrics,
    compute_treeshap,
    regression_metrics,
)

PAKISTAN_ABLATION_CONFIGS: dict[str, list[str]] = {
    "fire_only": PAKISTAN_FEATURE_GROUPS["fire"],
    "weather_only": PAKISTAN_FEATURE_GROUPS["weather"],
    "atmospheric_only": PAKISTAN_FEATURE_GROUPS["atmospheric"],
    "fire_plus_weather": PAKISTAN_FEATURE_GROUPS["fire"] + PAKISTAN_FEATURE_GROUPS["weather"],
    "environmental_no_persistence": (
        PAKISTAN_FEATURE_GROUPS["fire"]
        + PAKISTAN_FEATURE_GROUPS["weather"]
        + PAKISTAN_FEATURE_GROUPS["atmospheric"]
    ),
    "full_model": (
        PAKISTAN_FEATURE_GROUPS["fire"]
        + PAKISTAN_FEATURE_GROUPS["weather"]
        + PAKISTAN_FEATURE_GROUPS["atmospheric"]
        + PAKISTAN_FEATURE_GROUPS["persistence"]
    ),
}

MAJOR_CITIES: dict[str, tuple[float, float]] = {
    "Lahore": (31.5, 74.375),
    "Faisalabad": (31.5, 73.125),
    "Multan": (30.0, 71.25),
    "Bahawalpur": (29.5, 71.875),
    "Islamabad": (33.5, 73.125),
    "Peshawar": (34.0, 71.25),
    "DI_Khan": (32.0, 70.625),
    "Karachi": (25.0, 66.875),
    "Hyderabad": (25.5, 68.125),
    "Sukkur": (27.5, 68.75),
    "Quetta": (30.0, 66.875),
    "Gwadar": (25.0, 62.5),
    "Gilgit": (36.0, 74.375),
    "Skardu": (35.5, 75.625),
}


def pak_feature_to_group(feature_name: str) -> str:
    """Map feature name to its data source group."""
    for group, cols in PAKISTAN_FEATURE_GROUPS.items():
        if feature_name in cols:
            return group
    return "other"


def make_pak_xgb_classifier() -> xgb.XGBClassifier:
    """Histogram XGBoost classifier tuned for 280k spatio-temporal rows."""
    return xgb.XGBClassifier(
        n_estimators=300,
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


def make_pak_xgb_regressor(
    objective: str = "reg:squarederror",
    quantile_alpha: float | None = None,
) -> xgb.XGBRegressor:
    """Histogram XGBoost regressor tuned for 280k spatio-temporal rows."""
    kwargs: dict[str, Any] = {
        "n_estimators": 320,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "min_child_weight": 10,
        "tree_method": "hist",
        "objective": objective,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    if quantile_alpha is not None:
        kwargs["quantile_alpha"] = quantile_alpha
    return xgb.XGBRegressor(**kwargs)


def fit_pak_platt_calibrator(X_train: pd.DataFrame, y_train: np.ndarray) -> LogisticRegression:
    """Fit Platt scaling using 5-fold StratifiedKFold out-of-fold logits."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.full(len(y_train), np.nan, dtype=float)
    for tr_idx, va_idx in skf.split(X_train, y_train):
        fold_clf = make_pak_xgb_classifier()
        fold_clf.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_probs[va_idx] = fold_clf.predict_proba(X_train.iloc[va_idx])[:, 1]

    eps = 1e-6
    clipped = np.clip(oof_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    calibrator = LogisticRegression(random_state=RANDOM_STATE)
    calibrator.fit(logits, y_train)
    return calibrator


def run_pakistan_ablation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_cls_train: np.ndarray,
    y_cls_test: np.ndarray,
    y_reg_train: np.ndarray,
    y_reg_test: np.ndarray,
) -> pd.DataFrame:
    """Evaluate environmental data-source contributions across all of Pakistan."""
    rows = []
    for name, cols in PAKISTAN_ABLATION_CONFIGS.items():
        X_tr, X_te = train_df[cols], test_df[cols]
        calibrator = fit_pak_platt_calibrator(X_tr, y_cls_train)
        clf = make_pak_xgb_classifier()
        clf.fit(X_tr, y_cls_train)
        cal_probs = apply_platt_calibration(calibrator, clf.predict_proba(X_te)[:, 1])
        cls_m = classify_metrics(y_cls_test, cal_probs)

        reg = make_pak_xgb_regressor()
        reg.fit(X_tr, y_reg_train)
        reg_pred = reg.predict(X_te)
        reg_m = regression_metrics(y_reg_test, reg_pred)

        rows.append(
            {
                "ablation_subset": name,
                "num_features": len(cols),
                **{f"cls_{k}": round(v, 4) for k, v in cls_m.items()},
                **{f"reg_{k}": round(v, 4) for k, v in reg_m.items()},
            }
        )
    return pd.DataFrame(rows)


def evaluate_major_cities(test_preds: pd.DataFrame) -> pd.DataFrame:
    """Summarize test-set performance at representative cities across all Pakistan provinces."""
    rows = []
    for city, (glat, glon) in MAJOR_CITIES.items():
        sub = test_preds[(test_preds["grid_lat"] == glat) & (test_preds["grid_lon"] == glon)]
        if sub.empty:
            continue
        y_true_c = sub["actual_elevated_risk"].to_numpy()
        y_prob_c = sub["pred_risk_prob_calibrated"].to_numpy()
        y_true_r = sub["actual_pm25_next1d"].to_numpy()
        y_pred_r = sub["pred_pm25_mse"].to_numpy()

        roc = float(roc_auc_score(y_true_c, y_prob_c)) if len(np.unique(y_true_c)) > 1 else np.nan
        ap = float(average_precision_score(y_true_c, y_prob_c)) if y_true_c.sum() > 0 else np.nan
        rows.append(
            {
                "city": city,
                "grid_lat": glat,
                "grid_lon": glon,
                "test_days": len(sub),
                "elevated_rate": round(float(y_true_c.mean()), 4),
                "mean_actual_pm25": round(float(y_true_r.mean()), 2),
                "roc_auc": round(roc, 4) if not np.isnan(roc) else None,
                "pr_auc": round(ap, 4) if not np.isnan(ap) else None,
                "mae": round(float(mean_absolute_error(y_true_r, y_pred_r)), 2),
                "r2": round(float(r2_score(y_true_r, y_pred_r)), 4),
            }
        )
    return pd.DataFrame(rows)


def train_pakistan_pipeline(
    dataset_csv: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Train All-Pakistan AgriShield AI models using stratified random 80/20 split."""
    df = pd.read_csv(dataset_csv)
    full_features = PAKISTAN_ABLATION_CONFIGS["full_model"]

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["target_elevated_risk"],
        random_state=RANDOM_STATE,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.sort_values(["grid_lat", "grid_lon", "date"]).reset_index(drop=True)

    X_train, X_test = train_df[full_features], test_df[full_features]
    y_cls_train = train_df["target_elevated_risk"].to_numpy(dtype=int)
    y_cls_test = test_df["target_elevated_risk"].to_numpy(dtype=int)
    y_reg_train = train_df["target_pm25_next1d"].to_numpy(dtype=float)
    y_reg_test = test_df["target_pm25_next1d"].to_numpy(dtype=float)

    # 1. Classification benchmark
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    logreg.fit(X_train, y_cls_train)
    logreg_probs = logreg.predict_proba(X_test)[:, 1]

    rf_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=10,
        max_samples=0.35,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_clf.fit(X_train, y_cls_train)
    rf_probs = rf_clf.predict_proba(X_test)[:, 1]

    platt_cal = fit_pak_platt_calibrator(X_train, y_cls_train)
    xgb_clf = make_pak_xgb_classifier()
    xgb_clf.fit(X_train, y_cls_train)
    xgb_raw_probs = xgb_clf.predict_proba(X_test)[:, 1]
    xgb_cal_probs = apply_platt_calibration(platt_cal, xgb_raw_probs)

    cls_comparison = {
        "logistic_regression": classify_metrics(y_cls_test, logreg_probs),
        "random_forest": classify_metrics(y_cls_test, rf_probs),
        "xgboost_raw": classify_metrics(y_cls_test, xgb_raw_probs),
        "xgboost_calibrated": classify_metrics(y_cls_test, xgb_cal_probs),
    }

    # 2. Regression + Quantile 80% prediction intervals
    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
        ]
    )
    ridge.fit(X_train, y_reg_train)
    ridge_pred = ridge.predict(X_test)

    xgb_reg = make_pak_xgb_regressor(objective="reg:squarederror")
    xgb_reg.fit(X_train, y_reg_train)
    xgb_pred = xgb_reg.predict(X_test)

    q_models: dict[str, xgb.XGBRegressor] = {}
    for label, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
        qm = make_pak_xgb_regressor(objective="reg:quantileerror", quantile_alpha=alpha)
        qm.fit(X_train, y_reg_train)
        q_models[label] = qm

    p10 = q_models["p10"].predict(X_test)
    p50 = q_models["p50"].predict(X_test)
    p90 = q_models["p90"].predict(X_test)
    q_stack = np.sort(np.vstack([p10, p50, p90]), axis=0)
    p10, p50, p90 = q_stack[0], q_stack[1], q_stack[2]

    interval_coverage_80 = float(np.mean((y_reg_test >= p10) & (y_reg_test <= p90)))
    mean_interval_width = float(np.mean(p90 - p10))

    reg_comparison = {
        "ridge": regression_metrics(y_reg_test, ridge_pred),
        "xgboost_mse": regression_metrics(y_reg_test, xgb_pred),
        "xgboost_quantile_p50": regression_metrics(y_reg_test, p50),
        "interval_80_empirical_coverage": interval_coverage_80,
        "interval_80_mean_width_ug_m3": mean_interval_width,
    }

    # 3. Ablation across all Pakistan
    ablation_df = run_pakistan_ablation(
        train_df, test_df, y_cls_train, y_cls_test, y_reg_train, y_reg_test
    )

    # 4. Exact TreeSHAP on held-out test sample (10,000 stratified test rows for speed)
    shap_sample = test_df.sample(n=min(10000, len(test_df)), random_state=RANDOM_STATE)
    shap_vals = compute_treeshap(xgb_clf, shap_sample[full_features])
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = pd.DataFrame(
        {
            "feature": full_features,
            "source_group": [pak_feature_to_group(f) for f in full_features],
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df["shap_share_pct"] = 100.0 * shap_df["mean_abs_shap"] / shap_df["mean_abs_shap"].sum()
    group_shap = (
        shap_df.groupby("source_group", as_index=False)["shap_share_pct"]
        .sum()
        .sort_values("shap_share_pct", ascending=False)
    )

    # 5. Uncertainty tiers & test prediction export
    risk_tiers = [assign_risk_tier(p) for p in xgb_cal_probs]
    tier_counts = pd.Series(risk_tiers).value_counts().to_dict()
    tier_pos_rates = (
        pd.DataFrame({"tier": risk_tiers, "actual": y_cls_test})
        .groupby("tier")["actual"]
        .mean()
        .round(4)
        .to_dict()
    )

    test_predictions = pd.DataFrame(
        {
            "grid_lat": test_df["grid_lat"],
            "grid_lon": test_df["grid_lon"],
            "date": test_df["date"],
            "actual_pm25_next1d": np.round(y_reg_test, 2),
            "actual_elevated_risk": y_cls_test,
            "pred_pm25_mse": np.round(xgb_pred, 2),
            "pred_pm25_p10": np.round(p10, 2),
            "pred_pm25_p50": np.round(p50, 2),
            "pred_pm25_p90": np.round(p90, 2),
            "pred_risk_prob_calibrated": np.round(xgb_cal_probs, 4),
            "risk_tier": risk_tiers,
            "local_veg_fire_count": test_df["local_veg_fire_count"],
            "regional_veg_fire_count": test_df["regional_veg_fire_count"],
            "aod_mean": np.round(test_df["aod_mean"], 3),
            "WS10M": np.round(test_df["WS10M"], 2),
        }
    )

    city_perf_df = evaluate_major_cities(test_predictions)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "scope": "All Pakistan (256 MERRA-2 grid cells)",
        "feature_names": full_features,
        "feature_groups": PAKISTAN_FEATURE_GROUPS,
        "elevated_threshold_ug_m3": ELEVATED_PM25_THRESHOLD,
        "uncertain_band": [UNCERTAIN_LOW, UNCERTAIN_HIGH],
        "xgb_classifier": xgb_clf,
        "platt_calibrator": platt_cal,
        "xgb_regressor": xgb_reg,
        "quantile_regressors": q_models,
        "logistic_baseline": logreg,
        "rf_baseline": rf_clf,
        "ridge_baseline": ridge,
    }
    joblib.dump(bundle, models_dir / "agrishield_pakistan_bundle.joblib")

    ablation_df.to_csv(reports_dir / "pakistan_ablation_results.csv", index=False)
    shap_df.to_csv(reports_dir / "pakistan_feature_importance_shap.csv", index=False)
    city_perf_df.to_csv(reports_dir / "pakistan_regional_performance.csv", index=False)
    test_predictions.to_csv(reports_dir / "pakistan_test_predictions.csv", index=False)

    summary = {
        "scope": "All Pakistan (256 grid cells)",
        "split_strategy": f"stratified_random_{int((1 - TEST_SIZE) * 100)}_{int(TEST_SIZE * 100)}",
        "random_state": RANDOM_STATE,
        "elevated_risk_threshold_pm25_ug_m3": ELEVATED_PM25_THRESHOLD,
        "date_range": f"{df['date'].min()} to {df['date'].max()}",
        "num_grid_cells": int(df[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_elevated_rate": round(float(y_cls_train.mean()), 4),
        "test_elevated_rate": round(float(y_cls_test.mean()), 4),
        "classification_models": cls_comparison,
        "regression_models": reg_comparison,
        "uncertainty_tier_counts_test": tier_counts,
        "uncertainty_tier_observed_elevated_rate_test": tier_pos_rates,
        "shap_source_group_share_pct": {
            row["source_group"]: round(float(row["shap_share_pct"]), 2)
            for _, row in group_shap.iterrows()
        },
    }
    with (reports_dir / "pakistan_evaluation_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train All-Pakistan AgriShield AI models.")
    parser.add_argument("--dataset", type=Path, default=Path("data/pakistan_modeling_dataset.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    summary = train_pakistan_pipeline(args.dataset, args.models_dir, args.reports_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
