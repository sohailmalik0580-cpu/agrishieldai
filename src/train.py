"""Train and evaluate AgriShield AI models for Bahawalpur district smoke-risk intelligence."""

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

from build_features import ELEVATED_PM25_THRESHOLD, FEATURE_GROUPS

RANDOM_STATE = 42
TEST_SIZE = 0.20
UNCERTAIN_LOW = 0.35
UNCERTAIN_HIGH = 0.65

ABLATION_CONFIGS: dict[str, list[str]] = {
    "fire_only": FEATURE_GROUPS["fire"],
    "weather_only": FEATURE_GROUPS["weather"],
    "atmospheric_only": FEATURE_GROUPS["atmospheric"],
    "fire_plus_weather": FEATURE_GROUPS["fire"] + FEATURE_GROUPS["weather"],
    "environmental_no_persistence": (
        FEATURE_GROUPS["fire"] + FEATURE_GROUPS["weather"] + FEATURE_GROUPS["atmospheric"]
    ),
    "full_model": (
        FEATURE_GROUPS["fire"]
        + FEATURE_GROUPS["weather"]
        + FEATURE_GROUPS["atmospheric"]
        + FEATURE_GROUPS["persistence"]
    ),
}


def feature_to_source_group(feature_name: str) -> str:
    """Map an engineered feature name back to its environmental data source."""
    for group, cols in FEATURE_GROUPS.items():
        if feature_name in cols:
            return group
    return "other"


def make_xgb_classifier(pos_weight: float = 1.0) -> xgb.XGBClassifier:
    """Construct regularized XGBoost classifier suited for daily district time series."""
    return xgb.XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        min_child_weight=5,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=4,
    )


def make_xgb_regressor(objective: str = "reg:squarederror", quantile_alpha: float | None = None) -> xgb.XGBRegressor:
    """Construct regularized XGBoost regressor (MSE or quantile loss)."""
    kwargs: dict[str, Any] = {
        "n_estimators": 280,
        "max_depth": 4,
        "learning_rate": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "min_child_weight": 5,
        "objective": objective,
        "random_state": RANDOM_STATE,
        "n_jobs": 4,
    }
    if quantile_alpha is not None:
        kwargs["quantile_alpha"] = quantile_alpha
    return xgb.XGBRegressor(**kwargs)


def fit_platt_calibrator(X_train: pd.DataFrame, y_train: np.ndarray) -> LogisticRegression:
    """Fit Platt probability scaling using 5-fold stratified out-of-fold logits."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.full(len(y_train), np.nan, dtype=float)

    for tr_idx, va_idx in skf.split(X_train, y_train):
        y_tr = y_train[tr_idx]
        if len(np.unique(y_tr)) < 2:
            continue
        fold_clf = make_xgb_classifier(pos_weight=1.0)
        fold_clf.fit(X_train.iloc[tr_idx], y_tr)
        oof_probs[va_idx] = fold_clf.predict_proba(X_train.iloc[va_idx])[:, 1]

    valid_mask = ~np.isnan(oof_probs)
    eps = 1e-6
    clipped = np.clip(oof_probs[valid_mask], eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    calibrator = LogisticRegression(random_state=RANDOM_STATE)
    calibrator.fit(logits, y_train[valid_mask])
    return calibrator


def apply_platt_calibration(calibrator: LogisticRegression, raw_probs: np.ndarray) -> np.ndarray:
    """Convert raw model probabilities to calibrated probabilities."""
    eps = 1e-6
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def classify_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute binary classification and probability-calibration metrics."""
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "f1": float(f1_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "brier_score": float(brier_score_loss(y_true, probs)),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute continuous PM2.5 regression metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def assign_risk_tier(prob: float) -> str:
    """Map calibrated probability into actionable tier communicating uncertainty."""
    if prob < UNCERTAIN_LOW:
        return "Low Risk"
    if prob < UNCERTAIN_HIGH:
        return "Uncertain - Monitor"
    return "Elevated Risk"


def compute_treeshap(xgb_model: xgb.XGBClassifier | xgb.XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    """Compute exact per-row TreeSHAP values using XGBoost's native pred_contribs."""
    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(X, feature_names=list(X.columns))
    contribs = booster.predict(dmat, pred_contribs=True)
    # Last column is the bias/expected value term
    return contribs[:, :-1]


def run_ablation_study(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_cls_train: np.ndarray,
    y_cls_test: np.ndarray,
    y_reg_train: np.ndarray,
    y_reg_test: np.ndarray,
) -> pd.DataFrame:
    """Evaluate how each environmental data source contributes on the 2025 test set."""
    rows = []
    for name, cols in ABLATION_CONFIGS.items():
        X_tr = train_df[cols]
        X_te = test_df[cols]

        calibrator = fit_platt_calibrator(X_tr, y_cls_train)
        clf = make_xgb_classifier()
        clf.fit(X_tr, y_cls_train)
        raw_probs = clf.predict_proba(X_te)[:, 1]
        cal_probs = apply_platt_calibration(calibrator, raw_probs)
        cls_m = classify_metrics(y_cls_test, cal_probs)

        reg = make_xgb_regressor()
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


def train_pipeline(
    dataset_csv: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Run full training, baseline comparison, ablation, uncertainty, and SHAP export."""
    df = pd.read_csv(dataset_csv).sort_values("date").reset_index(drop=True)
    full_features = ABLATION_CONFIGS["full_model"]

    # Stratified random 80/20 split across all 2023-2025 days
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["target_elevated_risk"],
        random_state=RANDOM_STATE,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.sort_values("date").reset_index(drop=True)

    X_train = train_df[full_features]
    X_test = test_df[full_features]
    y_cls_train = train_df["target_elevated_risk"].to_numpy(dtype=int)
    y_cls_test = test_df["target_elevated_risk"].to_numpy(dtype=int)
    y_reg_train = train_df["target_pm25_next1d"].to_numpy(dtype=float)
    y_reg_test = test_df["target_pm25_next1d"].to_numpy(dtype=float)

    # 1. Classification benchmark: LogisticRegression, RandomForest, Calibrated XGBoost
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    logreg.fit(X_train, y_cls_train)
    logreg_probs = logreg.predict_proba(X_test)[:, 1]

    rf_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=4,
    )
    rf_clf.fit(X_train, y_cls_train)
    rf_probs = rf_clf.predict_proba(X_test)[:, 1]

    platt_cal = fit_platt_calibrator(X_train, y_cls_train)
    xgb_clf = make_xgb_classifier()
    xgb_clf.fit(X_train, y_cls_train)
    xgb_raw_probs = xgb_clf.predict_proba(X_test)[:, 1]
    xgb_cal_probs = apply_platt_calibration(platt_cal, xgb_raw_probs)

    cls_comparison = {
        "logistic_regression": classify_metrics(y_cls_test, logreg_probs),
        "random_forest": classify_metrics(y_cls_test, rf_probs),
        "xgboost_raw": classify_metrics(y_cls_test, xgb_raw_probs),
        "xgboost_calibrated": classify_metrics(y_cls_test, xgb_cal_probs),
    }

    # 2. Regression benchmark + Quantile 80% prediction intervals
    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
        ]
    )
    ridge.fit(X_train, y_reg_train)
    ridge_pred = ridge.predict(X_test)

    xgb_reg = make_xgb_regressor(objective="reg:squarederror")
    xgb_reg.fit(X_train, y_reg_train)
    xgb_pred = xgb_reg.predict(X_test)

    q_models: dict[str, xgb.XGBRegressor] = {}
    for label, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
        qm = make_xgb_regressor(objective="reg:quantileerror", quantile_alpha=alpha)
        qm.fit(X_train, y_reg_train)
        q_models[label] = qm

    pred_p10 = q_models["p10"].predict(X_test)
    pred_p50 = q_models["p50"].predict(X_test)
    pred_p90 = q_models["p90"].predict(X_test)
    # Enforce monotonic quantiles per row
    q_stack = np.sort(np.vstack([pred_p10, pred_p50, pred_p90]), axis=0)
    pred_p10, pred_p50, pred_p90 = q_stack[0], q_stack[1], q_stack[2]

    interval_coverage_80 = float(np.mean((y_reg_test >= pred_p10) & (y_reg_test <= pred_p90)))
    mean_interval_width = float(np.mean(pred_p90 - pred_p10))

    reg_comparison = {
        "ridge": regression_metrics(y_reg_test, ridge_pred),
        "xgboost_mse": regression_metrics(y_reg_test, xgb_pred),
        "xgboost_quantile_p50": regression_metrics(y_reg_test, pred_p50),
        "interval_80_empirical_coverage": interval_coverage_80,
        "interval_80_mean_width_ug_m3": mean_interval_width,
    }

    # 3. Data-source ablation study
    ablation_df = run_ablation_study(
        train_df, test_df, y_cls_train, y_cls_test, y_reg_train, y_reg_test
    )

    # 4. Exact TreeSHAP interpretability on 2025 held-out test set
    shap_vals = compute_treeshap(xgb_clf, X_test)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = pd.DataFrame(
        {
            "feature": full_features,
            "source_group": [feature_to_source_group(f) for f in full_features],
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df["shap_share_pct"] = 100.0 * shap_df["mean_abs_shap"] / shap_df["mean_abs_shap"].sum()

    group_shap = (
        shap_df.groupby("source_group", as_index=False)["shap_share_pct"]
        .sum()
        .sort_values("shap_share_pct", ascending=False)
    )

    # 5. Export predictions + uncertainty tiers for Streamlit prototype
    risk_tiers = [assign_risk_tier(p) for p in xgb_cal_probs]
    tier_series = pd.Series(risk_tiers)
    tier_counts = tier_series.value_counts().to_dict()
    tier_pos_rates = (
        pd.DataFrame({"tier": risk_tiers, "actual": y_cls_test})
        .groupby("tier")["actual"]
        .mean()
        .round(4)
        .to_dict()
    )

    test_predictions = pd.DataFrame(
        {
            "date": test_df["date"],
            "actual_pm25_next1d": np.round(y_reg_test, 2),
            "actual_elevated_risk": y_cls_test,
            "pred_pm25_mse": np.round(xgb_pred, 2),
            "pred_pm25_p10": np.round(pred_p10, 2),
            "pred_pm25_p50": np.round(pred_p50, 2),
            "pred_pm25_p90": np.round(pred_p90, 2),
            "interval_width_80": np.round(pred_p90 - pred_p10, 2),
            "pred_risk_prob_calibrated": np.round(xgb_cal_probs, 4),
            "risk_tier": risk_tiers,
            "local_veg_fire_count": test_df["local_veg_fire_count"],
            "local_static_hotspot_count": test_df["local_static_hotspot_count"],
            "regional_veg_fire_count": test_df["regional_veg_fire_count"],
            "aod_mean": np.round(test_df["aod_mean"], 3),
            "WS10M": np.round(test_df["WS10M"], 2),
        }
    )

    # Top-3 SHAP drivers per test day
    top_drivers = []
    for i in range(len(X_test)):
        row_shap = shap_vals[i]
        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        drivers_str = "; ".join(
            f"{full_features[j]} ({row_shap[j]:+.2f})" for j in top_idx
        )
        top_drivers.append(drivers_str)
    test_predictions["top_3_drivers"] = top_drivers

    # Save artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "feature_names": full_features,
        "feature_groups": FEATURE_GROUPS,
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
    joblib.dump(bundle, models_dir / "agrishield_bahawalpur_bundle.joblib")

    ablation_df.to_csv(reports_dir / "ablation_results.csv", index=False)
    shap_df.to_csv(reports_dir / "feature_importance_shap.csv", index=False)
    test_predictions.to_csv(reports_dir / "test_predictions.csv", index=False)

    summary = {
        "district": "Bahawalpur",
        "split_strategy": f"stratified_random_{int((1 - TEST_SIZE) * 100)}_{int(TEST_SIZE * 100)}",
        "random_state": RANDOM_STATE,
        "elevated_risk_threshold_pm25_ug_m3": ELEVATED_PM25_THRESHOLD,
        "date_range": f"{df['date'].min()} to {df['date'].max()}",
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
    with (reports_dir / "evaluation_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgriShield AI Bahawalpur prototype.")
    parser.add_argument("--dataset", type=Path, default=Path("data/bahawalpur_modeling_dataset.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    summary = train_pipeline(args.dataset, args.models_dir, args.reports_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
