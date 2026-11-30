"""Generate All-Pakistan spatial maps and training/evaluation plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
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


def plot_pakistan_spatial_risk_maps(
    dataset: pd.DataFrame,
    test_preds: pd.DataFrame,
    city_perf: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot P01: Pakistan 256-cell mean PM2.5, fire density, and predicted vs actual risk map."""
    cell_obs = (
        dataset.groupby(["grid_lat", "grid_lon"], as_index=False)
        .agg(
            mean_pm25=("pm2_5_mean", "mean"),
            elevated_pct=("target_elevated_risk", lambda s: 100.0 * s.mean()),
            total_veg_fires=("local_veg_fire_count", "sum"),
            mean_temp=("T2M", "mean"),
        )
    )
    cell_pred = (
        test_preds.groupby(["grid_lat", "grid_lon"], as_index=False)
        .agg(
            pred_pm25=("pred_pm25_mse", "mean"),
            actual_pm25=("actual_pm25_next1d", "mean"),
        )
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4))

    sc0 = axes[0].scatter(
        cell_obs["grid_lon"],
        cell_obs["grid_lat"],
        c=cell_obs["mean_pm25"],
        cmap="YlOrRd",
        s=95,
        marker="s",
        edgecolor="white",
        linewidth=0.3,
    )
    axes[0].set_title("Pakistan Mean PM2.5 (µg/m³) Across 256 Grid Cells")
    axes[0].set_xlabel("Longitude (°E)")
    axes[0].set_ylabel("Latitude (°N)")
    fig.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.04, label="PM2.5 (µg/m³)")

    sc1 = axes[1].scatter(
        cell_obs["grid_lon"],
        cell_obs["grid_lat"],
        c=np.log1p(cell_obs["total_veg_fires"]),
        cmap="Oranges",
        s=95,
        marker="s",
        edgecolor="white",
        linewidth=0.3,
    )
    axes[1].set_title("Pakistan VIIRS Vegetation Fires (log1p Total, 2023–2025)")
    axes[1].set_xlabel("Longitude (°E)")
    fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04, label="log1p(Fires)")

    sc2 = axes[2].scatter(
        cell_pred["grid_lon"],
        cell_pred["grid_lat"],
        c=cell_pred["pred_pm25"],
        cmap="YlOrRd",
        s=95,
        marker="s",
        edgecolor="white",
        linewidth=0.3,
        vmin=cell_obs["mean_pm25"].min(),
        vmax=cell_obs["mean_pm25"].max(),
    )
    for _, row in city_perf.head(8).iterrows():
        if row["city"] in {"Faisalabad"}:
            continue
        axes[2].text(row["grid_lon"] + 0.15, row["grid_lat"], row["city"], fontsize=7, fontweight="bold", color="#111111")
    axes[2].set_title("Test-Set Predicted Mean PM2.5 Across Pakistan")
    axes[2].set_xlabel("Longitude (°E)")
    fig.colorbar(sc2, ax=axes[2], fraction=0.046, pad=0.04, label="Pred PM2.5 (µg/m³)")

    fig.tight_layout()
    fig.savefig(out_dir / "pak_01_spatial_risk_maps.png")
    plt.close(fig)


def plot_pakistan_regional_performance(city_perf: pd.DataFrame, out_dir: Path) -> None:
    """Plot P02: Regional performance (R2, MAE, mean PM2.5) across major Pakistan cities."""
    df = city_perf.sort_values("mean_actual_pm25", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    y = np.arange(len(df))
    axes[0].barh(y, df["mean_actual_pm25"], color="#6baed6", edgecolor="#08519c", label="Mean Actual PM2.5")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["city"])
    axes[0].set_xlabel("Mean PM2.5 (µg/m³)")
    axes[0].set_title("Mean PM2.5 Across Representative Pakistan Cities")
    for idx, (pm, mae) in enumerate(zip(df["mean_actual_pm25"], df["mae"])):
        axes[0].text(pm + 1.0, idx, f"{pm:.1f} (MAE {mae:.1f})", va="center", fontsize=8)

    valid_auc = df.dropna(subset=["roc_auc"])
    y2 = np.arange(len(valid_auc))
    w = 0.38
    axes[1].barh(y2 - w / 2, valid_auc["r2"], height=w, color="#238b45", label="R² (PM2.5)")
    axes[1].barh(y2 + w / 2, valid_auc["roc_auc"], height=w, color="#d95f02", label="ROC-AUC (Risk >= 55)")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(valid_auc["city"])
    axes[1].set_xlim(0, 1.1)
    axes[1].set_xlabel("Score")
    axes[1].set_title("Model Skill Across Pakistan Regions (Held-Out Test)")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "pak_02_regional_city_performance.png")
    plt.close(fig)


def plot_pakistan_roc_pr_calibration(
    bundle: dict,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_dir: Path,
) -> None:
    """Plot P03: All-Pakistan ROC, Precision-Recall, Calibration & Uncertainty Tiers."""
    logreg_p = bundle["logistic_baseline"].predict_proba(X_test)[:, 1]
    rf_p = bundle["rf_baseline"].predict_proba(X_test)[:, 1]
    xgb_raw = bundle["xgb_classifier"].predict_proba(X_test)[:, 1]
    xgb_cal = apply_platt_calibration(bundle["platt_calibrator"], xgb_raw)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6))

    for name, probs, color, ls in [
        ("Logistic Regression", logreg_p, "#1b9e77", "--"),
        ("Random Forest", rf_p, "#7570b3", "-."),
        ("XGBoost (Calibrated)", xgb_cal, "#d95f02", "-"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[0, 0].plot(fpr, tpr, color=color, ls=ls, lw=2, label=f"{name} (AUC={roc_auc_score(y_test, probs):.3f})")
        axes[0, 1].plot(rec, prec, color=color, ls=ls, lw=2, label=f"{name} (AP={average_precision_score(y_test, probs):.3f})")

    axes[0, 0].plot([0, 1], [0, 1], "k:", lw=1.1)
    axes[0, 0].set_title(f"All-Pakistan ROC Curve ({len(y_test):,} Test Grid-Days)")
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].legend(loc="lower right", fontsize=8.5)

    axes[0, 1].axhline(y_test.mean(), color="gray", ls=":", lw=1.1, label=f"Prevalence ({y_test.mean():.2f})")
    axes[0, 1].set_title("All-Pakistan Precision–Recall Curve")
    axes[0, 1].set_xlabel("Recall")
    axes[0, 1].set_ylabel("Precision")
    axes[0, 1].legend(loc="lower left", fontsize=8.5)

    for name, probs, color, marker in [
        ("XGBoost Raw", xgb_raw, "#6baed6", "o"),
        ("XGBoost Calibrated", xgb_cal, "#d95f02", "s"),
        ("Logistic Regression", logreg_p, "#1b9e77", "^"),
    ]:
        prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
        axes[1, 0].plot(prob_pred, prob_true, marker=marker, lw=1.8, color=color, label=name)
    axes[1, 0].plot([0, 1], [0, 1], "k:", lw=1.1, label="Perfect Calibration")
    axes[1, 0].set_title("All-Pakistan Probability Calibration")
    axes[1, 0].set_xlabel("Mean Predicted Probability")
    axes[1, 0].set_ylabel("Observed Elevated-Risk Fraction")
    axes[1, 0].legend(loc="upper left", fontsize=8.5)

    tiers = [assign_risk_tier(p) for p in xgb_cal]
    tier_order = ["Low Risk", "Uncertain - Monitor", "Elevated Risk"]
    tier_df = pd.DataFrame({"tier": tiers, "actual": y_test})
    counts = [int((tier_df["tier"] == t).sum()) for t in tier_order]
    rates = [100.0 * float(tier_df.loc[tier_df["tier"] == t, "actual"].mean()) for t in tier_order]
    bars = axes[1, 1].bar(tier_order, rates, color=["#2ca25f", "#fecc5c", "#de2d26"], edgecolor="#333333")
    axes[1, 1].set_ylim(0, 108)
    axes[1, 1].set_title("All-Pakistan Observed Elevated-Risk Rate by Tier")
    axes[1, 1].set_ylabel("Observed Elevated PM2.5 Days (%)")
    for bar, cnt, rate in zip(bars, counts, rates):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, rate + 2.0, f"{rate:.1f}%\n(n={cnt:,})", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "pak_03_classification_calibration_tiers.png")
    plt.close(fig)


def plot_pakistan_ablation_shap_learning(
    ablation: pd.DataFrame,
    shap_df: pd.DataFrame,
    summary: dict,
    dataset: pd.DataFrame,
    bundle: dict,
    out_dir: Path,
) -> None:
    """Plot P04 & P05: Ablation, TreeSHAP, and Learning Curves across All Pakistan."""
    # P04: Ablation + SHAP
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6))

    labels = ["Fire only", "Weather only", "Atmospheric", "Fire+Weather", "Env (No Pers.)", "Full Model"]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, ablation["cls_roc_auc"], width=w, color="#2171b5", label="ROC-AUC")
    axes[0].bar(x + w / 2, ablation["reg_r2"], width=w, color="#238b45", label="R² (PM2.5)")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    axes[0].set_title("All-Pakistan Data-Source Ablation (256 Cells)")
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right", fontsize=8.5)
    for i, (auc_v, r2_v) in enumerate(zip(ablation["cls_roc_auc"], ablation["reg_r2"])):
        axes[0].text(i - w / 2, auc_v + 0.015, f"{auc_v:.2f}", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(i + w / 2, r2_v + 0.015, f"{r2_v:.2f}", ha="center", va="bottom", fontsize=7.5)

    top15 = shap_df.head(15).iloc[::-1]
    colors = [SOURCE_COLORS.get(g, "#636363") for g in top15["source_group"]]
    axes[1].barh(top15["feature"], top15["mean_abs_shap"], color=colors)
    axes[1].set_title("All-Pakistan Top 15 Features by Mean |TreeSHAP|")
    axes[1].set_xlabel("Mean |SHAP Contribution| (log-odds)")

    fig.tight_layout()
    fig.savefig(out_dir / "pak_04_ablation_and_shap.png")
    plt.close(fig)

    # P05: Learning Curves + Regression Scatter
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
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, min_child_weight=10,
        tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
    )
    clf.fit(X_tr, y_cls_tr, eval_set=[(X_tr, y_cls_tr), (X_te, y_cls_te)], verbose=False)
    cls_hist = clf.evals_result()

    reg = xgb.XGBRegressor(
        n_estimators=320, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, min_child_weight=10,
        tree_method="hist", eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1,
    )
    reg.fit(X_tr, y_reg_tr, eval_set=[(X_tr, y_reg_tr), (X_te, y_reg_te)], verbose=False)
    reg_hist = reg.evals_result()

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    axes[0].plot(cls_hist["validation_0"]["logloss"], label="Train LogLoss", color="#2171b5", lw=1.8)
    axes[0].plot(cls_hist["validation_1"]["logloss"], label="Test LogLoss", color="#d95f02", lw=1.8)
    axes[0].set_title("All-Pakistan XGBoost Classifier Learning Curve")
    axes[0].set_xlabel("Boosting Round")
    axes[0].set_ylabel("LogLoss")
    axes[0].legend(loc="upper right")

    axes[1].plot(reg_hist["validation_0"]["rmse"], label="Train RMSE", color="#2171b5", lw=1.8)
    axes[1].plot(reg_hist["validation_1"]["rmse"], label="Test RMSE", color="#d95f02", lw=1.8)
    axes[1].set_title("All-Pakistan XGBoost Regressor Learning Curve")
    axes[1].set_xlabel("Boosting Round")
    axes[1].set_ylabel("RMSE (µg/m³)")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "pak_05_training_learning_curves.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate All-Pakistan figures.")
    parser.add_argument("--dataset-csv", type=Path, default=Path("data/pakistan_modeling_dataset.csv"))
    parser.add_argument("--bundle-path", type=Path, default=Path("models/agrishield_pakistan_bundle.joblib"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(args.dataset_csv)
    bundle = joblib.load(args.bundle_path)
    ablation = pd.read_csv(args.reports_dir / "pakistan_ablation_results.csv")
    shap_df = pd.read_csv(args.reports_dir / "pakistan_feature_importance_shap.csv")
    city_perf = pd.read_csv(args.reports_dir / "pakistan_regional_performance.csv")
    test_preds = pd.read_csv(args.reports_dir / "pakistan_test_predictions.csv")
    with (args.reports_dir / "pakistan_evaluation_summary.json").open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    _, test_df = train_test_split(
        dataset,
        test_size=TEST_SIZE,
        stratify=dataset["target_elevated_risk"],
        random_state=RANDOM_STATE,
    )
    test_df = test_df.sort_values(["grid_lat", "grid_lon", "date"]).reset_index(drop=True)
    X_test = test_df[bundle["feature_names"]]
    y_test = test_df["target_elevated_risk"].to_numpy(dtype=int)

    plot_pakistan_spatial_risk_maps(dataset, test_preds, city_perf, args.out_dir)
    plot_pakistan_regional_performance(city_perf, args.out_dir)
    plot_pakistan_roc_pr_calibration(bundle, X_test, y_test, args.out_dir)
    plot_pakistan_ablation_shap_learning(ablation, shap_df, summary, dataset, bundle, args.out_dir)

    created = sorted(p.name for p in args.out_dir.glob("pak_*.png"))
    print(f"Generated {len(created)} All-Pakistan figures in {args.out_dir}:")
    for name in created:
        print(f" - {name}")


if __name__ == "__main__":
    main()
