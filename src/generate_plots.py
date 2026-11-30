"""Generate original dataset visualizations and training/evaluation plots for AgriShield AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from build_features import BAHAWALPUR_LAT, BAHAWALPUR_LON, ELEVATED_PM25_THRESHOLD, LOCAL_RADIUS_KM, REGIONAL_RADIUS_KM
from train import RANDOM_STATE, TEST_SIZE, apply_platt_calibration, assign_risk_tier

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

SOURCE_COLORS = {
    "fire": "#d95f02",
    "weather": "#1b9e77",
    "atmospheric": "#7570b3",
    "persistence": "#386cb0",
}


def circle_coords(lat0: float, lon0: float, radius_km: float, n: int = 180) -> tuple[np.ndarray, np.ndarray]:
    """Approximate lat/lon circle around (lat0, lon0) for spatial ring overlay."""
    angles = np.linspace(0, 2 * np.pi, n)
    dlat = (radius_km / 111.32) * np.sin(angles)
    dlon = (radius_km / (111.32 * np.cos(np.radians(lat0)))) * np.cos(angles)
    return lat0 + dlat, lon0 + dlon


def plot_original_spatial_and_counts(viirs: pd.DataFrame, out_dir: Path) -> None:
    """Plot 01: Pakistan VIIRS spatial map with Bahawalpur rings + yearly/confidence breakdown."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    ax = axes[0]
    veg = viirs[viirs["type"] == 0]
    static = viirs[viirs["type"] == 2]
    ax.scatter(veg["longitude"], veg["latitude"], s=1.5, alpha=0.20, color="#e6550d", label=f"Vegetation Fire (type=0, n={len(veg):,})", rasterized=True)
    ax.scatter(static["longitude"], static["latitude"], s=3.0, alpha=0.35, color="#636363", label=f"Static/Industrial (type=2, n={len(static):,})", rasterized=True)

    for r_km, ls, lbl in [(LOCAL_RADIUS_KM, "-", "80 km Local Zone"), (REGIONAL_RADIUS_KM, "--", "300 km Regional Zone")]:
        c_lat, c_lon = circle_coords(BAHAWALPUR_LAT, BAHAWALPUR_LON, r_km)
        ax.plot(c_lon, c_lat, linestyle=ls, linewidth=1.8, color="#08519c", label=lbl)

    ax.scatter([BAHAWALPUR_LON], [BAHAWALPUR_LAT], s=70, color="#08519c", marker="*", zorder=5, label="Bahawalpur Center")
    ax.set_title("Pakistan VIIRS Thermal Hotspots (2023–2025) & Bahawalpur Study Zones")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(loc="upper left", fontsize=8.5, markerscale=3)

    ax2 = axes[1]
    viirs["year"] = viirs["acq_date"].str.slice(0, 4)
    ct = pd.crosstab(viirs["year"], viirs["confidence"])[["l", "n", "h"]]
    ct.columns = ["Low (l)", "Nominal (n)", "High (h)"]
    ct.plot(kind="bar", stacked=True, ax=ax2, color=["#bdd7e7", "#6baed6", "#08519c"], edgecolor="white")
    ax2.set_title("VIIRS Detections by Year & Confidence Level")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Hotspot Detections")
    ax2.tick_params(axis="x", rotation=0)
    for idx, total in enumerate(ct.sum(axis=1)):
        ax2.text(idx, total + 1200, f"{total:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "01_pakistan_fire_spatial_map.png")
    plt.close(fig)


def plot_seasonal_fires_and_weather(viirs: pd.DataFrame, weather: pd.DataFrame, dataset: pd.DataFrame, out_dir: Path) -> None:
    """Plot 02: Monthly fire activity alongside Bahawalpur meteorological cycles."""
    viirs_m = viirs.assign(ym=viirs["acq_date"].str.slice(0, 7))
    pak_veg_m = viirs_m[viirs_m["type"] == 0].groupby("ym").size()

    ds_m = dataset.assign(ym=dataset["date"].str.slice(0, 7))
    bwp_veg_m = ds_m.groupby("ym")["local_veg_fire_count"].sum()
    reg_veg_m = ds_m.groupby("ym")["regional_veg_fire_count"].sum()

    w_m = weather.assign(ym=weather["date"].str.slice(0, 7)).groupby("ym")[["T2M", "RH2M", "WS10M", "PRECTOTCORR"]].mean()
    dates = pd.to_datetime(w_m.index + "-01")

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.2), sharex=True)

    axes[0].bar(dates, pak_veg_m.reindex(w_m.index, fill_value=0), width=20, color="#fdbe85", label="All Pakistan Veg Fires (type=0)")
    axes[0].plot(dates, reg_veg_m.reindex(w_m.index, fill_value=0), color="#d94701", marker="o", ms=3.5, lw=1.8, label="Regional Punjab (80–300 km)")
    axes[0].plot(dates, bwp_veg_m.reindex(w_m.index, fill_value=0), color="#7f2704", marker="s", ms=3.5, lw=1.8, label="Local Bahawalpur (<=80 km)")
    axes[0].set_ylabel("Monthly Fire Count")
    axes[0].set_title("Seasonal Dynamics: Satellite Vegetation Fires & Bahawalpur Weather (2023–2025)")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8.5)

    ax1_r = axes[1].twinx()
    l1 = axes[1].plot(dates, w_m["T2M"], color="#cb181d", lw=2, label="Temperature T2M (°C)")
    l2 = ax1_r.plot(dates, w_m["RH2M"], color="#2171b5", lw=2, linestyle="--", label="Relative Humidity RH2M (%)")
    axes[1].set_ylabel("Temp (°C)", color="#cb181d")
    ax1_r.set_ylabel("RH (%)", color="#2171b5")
    ax1_r.spines["top"].set_visible(False)
    lines = l1 + l2
    axes[1].legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.5)

    ax2_r = axes[2].twinx()
    b1 = axes[2].bar(dates, w_m["PRECTOTCORR"], width=18, color="#6baed6", alpha=0.7, label="Mean Precip (mm/day)")
    l3 = ax2_r.plot(dates, w_m["WS10M"], color="#238b45", lw=2, label="Wind Speed WS10M (m/s)")
    axes[2].set_ylabel("Precip (mm/day)", color="#2171b5")
    ax2_r.set_ylabel("Wind Speed (m/s)", color="#238b45")
    ax2_r.spines["top"].set_visible(False)
    axes[2].legend([b1, l3[0]], ["Mean Precip (mm/day)", "Wind Speed WS10M (m/s)"], loc="upper left", fontsize=8.5)
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(out_dir / "02_seasonal_fires_and_weather.png")
    plt.close(fig)


def plot_bahawalpur_pm25_and_correlations(dataset: pd.DataFrame, out_dir: Path) -> None:
    """Plot 03: Daily PM2.5 timeline, monthly PM2.5 seasonality, and feature correlations."""
    df = dataset.copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["month"] = df["dt"].dt.month

    fig = plt.figure(figsize=(13.5, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])

    ax_top = fig.add_subplot(gs[0, :])
    ax_top.plot(df["dt"], df["pm2_5_mean"], color="#2b5c8f", lw=1.1, label="Daily Mean PM2.5 (µg/m³)")
    ax_top.axhline(ELEVATED_PM25_THRESHOLD, color="#cb181d", ls="--", lw=1.4, label=f"Elevated Risk Threshold ({ELEVATED_PM25_THRESHOLD} µg/m³)")
    ax_top.fill_between(
        df["dt"],
        ELEVATED_PM25_THRESHOLD,
        df["pm2_5_mean"],
        where=df["pm2_5_mean"] >= ELEVATED_PM25_THRESHOLD,
        color="#fc9272",
        alpha=0.45,
        label="Elevated Pollution Episode",
    )
    ax_top.set_title("Bahawalpur District Daily PM2.5 & Elevated Smoke/Pollution Episodes (2023–2025)")
    ax_top.set_ylabel("PM2.5 (µg/m³)")
    ax_top.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax_top.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax_box = fig.add_subplot(gs[1, 0])
    month_groups = [df.loc[df["month"] == m, "pm2_5_mean"].to_numpy() for m in range(1, 13)]
    bp = ax_box.boxplot(month_groups, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#9ecae1")
        patch.set_edgecolor("#08519c")
    ax_box.axhline(ELEVATED_PM25_THRESHOLD, color="#cb181d", ls="--", lw=1.2)
    ax_box.set_xticks(range(1, 13))
    ax_box.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax_box.set_title("Monthly PM2.5 Distribution (Bahawalpur)")
    ax_box.set_ylabel("PM2.5 (µg/m³)")

    ax_corr = fig.add_subplot(gs[1, 1])
    corr_cols = [
        "target_pm25_next1d",
        "pm2_5_mean",
        "aod_mean",
        "co_mean",
        "no2_mean",
        "T2M",
        "RH2M",
        "WS10M",
        "local_veg_fire_count",
        "regional_veg_fire_count",
    ]
    corr_labels = ["PM2.5(t+1)", "PM2.5(t)", "AOD", "CO", "NO2", "T2M", "RH2M", "WS10M", "LocalFire", "RegFire"]
    corr = df[corr_cols].corr().to_numpy()
    im = ax_corr.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax_corr.set_xticks(range(len(corr_labels)))
    ax_corr.set_xticklabels(corr_labels, rotation=45, ha="right", fontsize=8.5)
    ax_corr.set_yticks(range(len(corr_labels)))
    ax_corr.set_yticklabels(corr_labels, fontsize=8.5)
    ax_corr.set_title("Correlation Across Fire, Weather & Atmospheric Drivers")
    ax_corr.grid(False)
    for i in range(len(corr_labels)):
        for j in range(len(corr_labels)):
            val = corr[i, j]
            ax_corr.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(val) > 0.55 else "black")
    fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "03_bahawalpur_pm25_and_drivers.png")
    plt.close(fig)


def plot_roc_pr_calibration_uncertainty(
    bundle: dict,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_dir: Path,
) -> None:
    """Plot 04 & 05: ROC/PR curves, Calibration reliability diagram, and Uncertainty tiers."""
    logreg_p = bundle["logistic_baseline"].predict_proba(X_test)[:, 1]
    rf_p = bundle["rf_baseline"].predict_proba(X_test)[:, 1]
    xgb_raw = bundle["xgb_classifier"].predict_proba(X_test)[:, 1]
    xgb_cal = apply_platt_calibration(bundle["platt_calibrator"], xgb_raw)

    # Plot 04: ROC & PR
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    for name, probs, color, ls in [
        ("Logistic Regression", logreg_p, "#1b9e77", "--"),
        ("Random Forest", rf_p, "#7570b3", "-."),
        ("XGBoost (Calibrated)", xgb_cal, "#d95f02", "-"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(fpr, tpr, color=color, ls=ls, lw=2, label=f"{name} (AUC={roc_auc_score(y_test, probs):.3f})")
        axes[1].plot(rec, prec, color=color, ls=ls, lw=2, label=f"{name} (AP={average_precision_score(y_test, probs):.3f})")

    axes[0].plot([0, 1], [0, 1], color="gray", ls=":", lw=1.2)
    axes[0].set_title("ROC Curve — Elevated PM2.5 Risk (Held-Out Test)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].axhline(y_test.mean(), color="gray", ls=":", lw=1.2, label=f"Prevalence ({y_test.mean():.2f})")
    axes[1].set_title("Precision–Recall Curve — Elevated PM2.5 Risk")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "04_model_comparison_roc_pr.png")
    plt.close(fig)

    # Plot 05: Calibration + Uncertainty Tiers
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    for name, probs, color, marker in [
        ("XGBoost Raw", xgb_raw, "#6baed6", "o"),
        ("XGBoost Calibrated", xgb_cal, "#d95f02", "s"),
        ("Logistic Regression", logreg_p, "#1b9e77", "^"),
    ]:
        prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=8, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, marker=marker, lw=1.8, color=color, label=name)
    axes[0].plot([0, 1], [0, 1], "k:", lw=1.2, label="Perfect Calibration")
    axes[0].set_title("Probability Calibration (Reliability Diagram)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Elevated-Risk Fraction")
    axes[0].legend(loc="upper left", fontsize=8.5)

    tiers = [assign_risk_tier(p) for p in xgb_cal]
    tier_order = ["Low Risk", "Uncertain - Monitor", "Elevated Risk"]
    tier_df = pd.DataFrame({"tier": tiers, "actual": y_test})
    counts = [int((tier_df["tier"] == t).sum()) for t in tier_order]
    rates = [100.0 * float(tier_df.loc[tier_df["tier"] == t, "actual"].mean()) if (tier_df["tier"] == t).any() else 0.0 for t in tier_order]
    bar_colors = ["#2ca25f", "#fecc5c", "#de2d26"]
    bars = axes[1].bar(tier_order, rates, color=bar_colors, edgecolor="#333333")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Observed Elevated-Risk Rate by Uncertainty Tier")
    axes[1].set_ylabel("Observed Elevated PM2.5 Days (%)")
    for bar, cnt, rate in zip(bars, counts, rates):
        axes[1].text(bar.get_x() + bar.get_width() / 2, rate + 2.5, f"{rate:.1f}%\n(n={cnt})", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "05_calibration_and_uncertainty.png")
    plt.close(fig)


def plot_regression_and_intervals(test_preds: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    """Plot 06: Actual vs Predicted PM2.5 timeline with 80% quantile band, scatter & residuals."""
    df = test_preds.sort_values("date").reset_index(drop=True)
    dt = pd.to_datetime(df["date"])
    y_true = df["actual_pm25_next1d"].to_numpy()
    y_pred = df["pred_pm25_mse"].to_numpy()

    fig = plt.figure(figsize=(13.2, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])

    ax_ts = fig.add_subplot(gs[0, :])
    ax_ts.fill_between(dt, df["pred_pm25_p10"], df["pred_pm25_p90"], color="#9ecae1", alpha=0.45, label="80% Quantile Interval (p10–p90)")
    ax_ts.plot(dt, y_true, color="#1f4e78", lw=1.4, label="Actual PM2.5(t+1)")
    ax_ts.plot(dt, y_pred, color="#d95f02", lw=1.2, ls="--", label="Predicted PM2.5 (XGBoost)")
    ax_ts.axhline(ELEVATED_PM25_THRESHOLD, color="#cb181d", ls=":", lw=1.2, label="Threshold (55 µg/m³)")
    cov = summary["regression_models"]["interval_80_empirical_coverage"] * 100
    ax_ts.set_title(f"Held-Out Test Predictions & 80% Uncertainty Band (Empirical Coverage = {cov:.1f}%)")
    ax_ts.set_ylabel("PM2.5 (µg/m³)")
    ax_ts.legend(loc="upper left", ncol=4, fontsize=8.5)
    ax_ts.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    ax_sc = fig.add_subplot(gs[1, 0])
    ax_sc.scatter(y_true, y_pred, alpha=0.6, s=24, color="#2b5c8f", edgecolor="white", linewidth=0.4)
    lim = max(y_true.max(), y_pred.max()) * 1.05
    ax_sc.plot([0, lim], [0, lim], "r--", lw=1.3, label="1:1 Line")
    m = summary["regression_models"]["xgboost_mse"]
    ax_sc.set_title(f"Actual vs Predicted PM2.5 (R²={m['r2']:.3f}, MAE={m['mae']:.2f}, RMSE={m['rmse']:.2f})")
    ax_sc.set_xlabel("Actual PM2.5 (µg/m³)")
    ax_sc.set_ylabel("Predicted PM2.5 (µg/m³)")
    ax_sc.legend(loc="upper left", fontsize=8.5)

    ax_res = fig.add_subplot(gs[1, 1])
    res = y_true - y_pred
    ax_res.hist(res, bins=26, color="#6baed6", edgecolor="white")
    ax_res.axvline(0.0, color="#cb181d", ls="--", lw=1.3)
    ax_res.set_title(f"Prediction Residual Distribution (Mean={res.mean():.2f}, Std={res.std():.2f})")
    ax_res.set_xlabel("Residual: Actual - Predicted (µg/m³)")
    ax_res.set_ylabel("Test Days")

    fig.tight_layout()
    fig.savefig(out_dir / "06_pm25_predictions_and_intervals.png")
    plt.close(fig)


def plot_ablation_and_shap(ablation: pd.DataFrame, shap_df: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    """Plot 07 & 08: Data-source ablation comparison and TreeSHAP interpretability."""
    # Plot 07: Ablation
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    labels = [
        "Fire only",
        "Weather only",
        "Atmospheric only",
        "Fire + Weather",
        "Env (No Persist.)",
        "Full Model",
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, ablation["cls_roc_auc"], width=w, color="#2171b5", label="ROC-AUC")
    axes[0].bar(x + w / 2, ablation["cls_pr_auc"], width=w, color="#d95f02", label="PR-AUC")
    axes[0].set_ylim(0.45, 1.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    axes[0].set_title("Data-Source Ablation: Classification (ROC-AUC & PR-AUC)")
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right", fontsize=8.5)
    for i, (r, p) in enumerate(zip(ablation["cls_roc_auc"], ablation["cls_pr_auc"])):
        axes[0].text(i - w / 2, r + 0.01, f"{r:.2f}", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(i + w / 2, p + 0.01, f"{p:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax_r2 = axes[1]
    ax_mae = ax_r2.twinx()
    b_r2 = ax_r2.bar(x - w / 2, ablation["reg_r2"], width=w, color="#238b45", label="R² (left)")
    b_mae = ax_mae.bar(x + w / 2, ablation["reg_mae"], width=w, color="#9e9ac8", label="MAE µg/m³ (right)")
    ax_r2.set_ylim(0, 0.95)
    ax_mae.set_ylim(0, 24)
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax_r2.set_title("Data-Source Ablation: PM2.5 Regression (R² & MAE)")
    ax_r2.set_ylabel("R²", color="#238b45")
    ax_mae.set_ylabel("MAE (µg/m³)", color="#6a51a3")
    ax_mae.spines["top"].set_visible(False)
    ax_r2.legend([b_r2, b_mae], ["R² (higher better)", "MAE µg/m³ (lower better)"], loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "07_data_source_ablation.png")
    plt.close(fig)

    # Plot 08: TreeSHAP Top 15 + Source Group Share
    top15 = shap_df.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.45, 1.0]})

    colors = [SOURCE_COLORS.get(g, "#636363") for g in top15["source_group"]]
    axes[0].barh(top15["feature"], top15["mean_abs_shap"], color=colors)
    axes[0].set_title("Top 15 Global Features by Mean |TreeSHAP|")
    axes[0].set_xlabel("Mean |SHAP Contribution| (log-odds)")

    group_shares = summary["shap_source_group_share_pct"]
    grp_names = list(group_shares.keys())
    grp_vals = list(group_shares.values())
    grp_cols = [SOURCE_COLORS.get(g, "#636363") for g in grp_names]
    bars = axes[1].bar([g.capitalize() for g in grp_names], grp_vals, color=grp_cols, edgecolor="#333333")
    axes[1].set_ylim(0, max(grp_vals) * 1.18)
    axes[1].set_title("Total Attribution Share by Environmental Data Source")
    axes[1].set_ylabel("Share of Total |SHAP| (%)")
    for b, v in zip(bars, grp_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "08_shap_interpretability.png")
    plt.close(fig)


def plot_training_learning_curves(dataset: pd.DataFrame, bundle: dict, out_dir: Path) -> None:
    """Plot 09: XGBoost train vs validation learning curves (LogLoss & RMSE over boosting rounds)."""
    features = bundle["feature_names"]
    train_df, test_df = train_test_split(
        dataset,
        test_size=TEST_SIZE,
        stratify=dataset["target_elevated_risk"],
        random_state=RANDOM_STATE,
    )
    X_tr, X_te = train_df[features], test_df[features]
    y_cls_tr, y_cls_te = train_df["target_elevated_risk"].to_numpy(), test_df["target_elevated_risk"].to_numpy()
    y_reg_tr, y_reg_te = train_df["target_pm25_next1d"].to_numpy(), test_df["target_pm25_next1d"].to_numpy()

    clf = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        min_child_weight=5,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=4,
    )
    clf.fit(X_tr, y_cls_tr, eval_set=[(X_tr, y_cls_tr), (X_te, y_cls_te)], verbose=False)
    cls_hist = clf.evals_result()

    reg = xgb.XGBRegressor(
        n_estimators=280,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        min_child_weight=5,
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=4,
    )
    reg.fit(X_tr, y_reg_tr, eval_set=[(X_tr, y_reg_tr), (X_te, y_reg_te)], verbose=False)
    reg_hist = reg.evals_result()

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    axes[0].plot(cls_hist["validation_0"]["logloss"], label="Train LogLoss", color="#2171b5", lw=1.8)
    axes[0].plot(cls_hist["validation_1"]["logloss"], label="Test LogLoss", color="#d95f02", lw=1.8)
    axes[0].set_title("XGBoost Classifier Learning Curve (LogLoss)")
    axes[0].set_xlabel("Boosting Round")
    axes[0].set_ylabel("LogLoss")
    axes[0].legend(loc="upper right")

    axes[1].plot(reg_hist["validation_0"]["rmse"], label="Train RMSE", color="#2171b5", lw=1.8)
    axes[1].plot(reg_hist["validation_1"]["rmse"], label="Test RMSE", color="#d95f02", lw=1.8)
    axes[1].set_title("XGBoost Regressor Learning Curve (RMSE)")
    axes[1].set_xlabel("Boosting Round")
    axes[1].set_ylabel("RMSE (µg/m³)")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "09_training_learning_curves.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dataset and training plots.")
    parser.add_argument("--combined-csv", type=Path, default=Path("combined_data.csv"))
    parser.add_argument("--weather-csv", type=Path, default=Path("bahawalpur_weather.csv"))
    parser.add_argument("--dataset-csv", type=Path, default=Path("data/bahawalpur_modeling_dataset.csv"))
    parser.add_argument("--bundle-path", type=Path, default=Path("models/agrishield_bahawalpur_bundle.joblib"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    viirs = pd.read_csv(args.combined_csv, usecols=["latitude", "longitude", "acq_date", "confidence", "type"])
    weather = pd.read_csv(args.weather_csv)
    dataset = pd.read_csv(args.dataset_csv).sort_values("date").reset_index(drop=True)
    bundle = joblib.load(args.bundle_path)

    ablation = pd.read_csv(args.reports_dir / "ablation_results.csv")
    shap_df = pd.read_csv(args.reports_dir / "feature_importance_shap.csv")
    test_preds = pd.read_csv(args.reports_dir / "test_predictions.csv")
    with (args.reports_dir / "evaluation_summary.json").open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    _, test_df = train_test_split(
        dataset,
        test_size=TEST_SIZE,
        stratify=dataset["target_elevated_risk"],
        random_state=RANDOM_STATE,
    )
    test_df = test_df.sort_values("date").reset_index(drop=True)
    X_test = test_df[bundle["feature_names"]]
    y_test = test_df["target_elevated_risk"].to_numpy(dtype=int)

    plot_original_spatial_and_counts(viirs, args.out_dir)
    plot_seasonal_fires_and_weather(viirs, weather, dataset, args.out_dir)
    plot_bahawalpur_pm25_and_correlations(dataset, args.out_dir)
    plot_roc_pr_calibration_uncertainty(bundle, X_test, y_test, args.out_dir)
    plot_regression_and_intervals(test_preds, summary, args.out_dir)
    plot_ablation_and_shap(ablation, shap_df, summary, args.out_dir)
    plot_training_learning_curves(dataset, bundle, args.out_dir)

    created = sorted(p.name for p in args.out_dir.glob("*.png"))
    print(f"Generated {len(created)} figures in {args.out_dir}:")
    for name in created:
        print(f" - {name}")


if __name__ == "__main__":
    main()
