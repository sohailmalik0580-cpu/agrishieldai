"""AgriShield AI — All-Pakistan 126-District Smoke, Fog & Fire Risk Dashboard."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from realtime import build_realtime_district_features  # noqa: E402
from train import apply_platt_calibration, assign_risk_tier, compute_treeshap  # noqa: E402

SMOKE_BUNDLE_PATH = ROOT_DIR / "models" / "agrishield_pakistan_bundle.joblib"
SMOKE_RT_BUNDLE_PATH = ROOT_DIR / "models" / "agrishield_smoke_fire_weather_bundle.joblib"
FIRE_BUNDLE_PATH = ROOT_DIR / "models" / "agrishield_fire_bundle.joblib"
DISTRICTS_PARQUET_PATH = ROOT_DIR / "data" / "pakistan_districts_features.parquet"
DISTRICTS_GEOJSON_PATH = ROOT_DIR / "data" / "pakistan_districts.geojson"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

st.set_page_config(
    page_title="AgriShield AI — All 126 Pakistan Districts Risk Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_models() -> tuple[dict, dict, dict]:
    """Load calibrated Full Smoke, Fire+Weather Smoke fallback, and Fire XGBoost bundles."""
    smoke_bundle = joblib.load(SMOKE_BUNDLE_PATH)
    smoke_rt_bundle = joblib.load(SMOKE_RT_BUNDLE_PATH)
    fire_bundle = joblib.load(FIRE_BUNDLE_PATH)
    return smoke_bundle, smoke_rt_bundle, fire_bundle


@st.cache_data
def load_district_data() -> pd.DataFrame:
    """Load precomputed 126-district historical daily feature table."""
    df = pd.read_parquet(DISTRICTS_PARQUET_PATH)
    return df.sort_values(["district", "date"]).reset_index(drop=True)


@st.cache_data
def load_district_geojson() -> dict:
    """Load simplified Pakistan ADM2 district polygon GeoJSON."""
    with DISTRICTS_GEOJSON_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl=1800)
def load_realtime_snapshot() -> tuple[pd.DataFrame, dict]:
    """Fetch live Open-Meteo weather, NASA FIRMS VIIRS fires, and optional CAMS AQ (30m TTL)."""
    return build_realtime_district_features()


@st.cache_data
def load_reports() -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load evaluation summaries, ablation results, SHAP importance, and city benchmarks."""
    with (REPORTS_DIR / "pakistan_evaluation_summary.json").open("r", encoding="utf-8") as fh:
        smoke_summary = json.load(fh)
    with (REPORTS_DIR / "pakistan_fire_evaluation.json").open("r", encoding="utf-8") as fh:
        fire_summary = json.load(fh)
    ablation = pd.read_csv(REPORTS_DIR / "pakistan_ablation_results.csv")
    shap_df = pd.read_csv(REPORTS_DIR / "pakistan_feature_importance_shap.csv")
    city_perf = pd.read_csv(REPORTS_DIR / "pakistan_regional_performance.csv")
    return smoke_summary, fire_summary, ablation, shap_df, city_perf


def compute_fog_risk_pct(
    t2m: np.ndarray,
    rh2m: np.ndarray,
    ws10m: np.ndarray,
    precip: np.ndarray,
) -> np.ndarray:
    """Estimate meteorological fog/inversion likelihood (%) from dew-point spread, RH, temp, wind, and rain."""
    a, b = 17.625, 243.04
    rh_clip = np.clip(rh2m, 1.0, 100.0)
    gamma = np.log(rh_clip / 100.0) + (a * t2m) / (b + t2m)
    dewpoint = (b * gamma) / (a - gamma)
    dew_spread = np.maximum(0.0, t2m - dewpoint)

    moisture_gate = 1.0 / (1.0 + np.exp((52.0 - rh_clip) / 6.5))
    cool_factor = 1.0 / (1.0 + np.exp((t2m - 17.5) / 3.5))
    calm_factor = 1.0 / (1.0 + np.exp((ws10m - 2.6) / 0.65))
    moist_factor = np.exp(-dew_spread / 5.5)
    rain_penalty = 1.1 * np.clip(precip / 5.0, 0.0, 1.0)

    logit = -1.6 + 2.6 * moist_factor + 1.5 * cool_factor + 1.2 * calm_factor - rain_penalty
    raw_prob = 1.0 / (1.0 + np.exp(-logit))
    return np.clip(moisture_gate * raw_prob * 100.0, 0.5, 99.5)


def apply_scenario_overrides(
    df: pd.DataFrame,
    temp_delta: float,
    rh_delta: float,
    wind_delta: float,
    fire_mult: float,
) -> pd.DataFrame:
    """Apply interactive What-If weather and fire adjustments to feature rows."""
    sim = df.copy()
    if temp_delta != 0.0:
        sim["T2M"] = sim["T2M"] + temp_delta
        sim["temp_3d_mean"] = sim["temp_3d_mean"] + temp_delta
    if rh_delta != 0.0:
        sim["RH2M"] = np.clip(sim["RH2M"] + rh_delta, 2.0, 100.0)
    if wind_delta != 0.0:
        sim["WS10M"] = np.maximum(0.2, sim["WS10M"] + wind_delta)
        sim["wind_3d_mean"] = np.maximum(0.2, sim["wind_3d_mean"] + wind_delta)

    sim["wind_stagnation_idx"] = 1.0 / (sim["WS10M"] + 0.5)
    es = 0.6108 * np.exp((17.27 * sim["T2M"]) / (sim["T2M"] + 237.3))
    sim["vpd_kpa"] = es * (1.0 - np.clip(sim["RH2M"], 0.0, 100.0) / 100.0)

    if fire_mult != 1.0:
        fire_scale_cols = [
            "local_veg_fire_count",
            "local_high_conf_count",
            "local_night_fire_count",
            "local_frp_sum",
            "local_frp_max",
            "regional_veg_fire_count",
            "regional_frp_sum",
            "local_veg_fire_3d_sum",
            "local_frp_3d_sum",
            "regional_veg_fire_3d_sum",
            "regional_frp_3d_sum",
            "local_veg_fire_7d_sum",
            "regional_frp_7d_sum",
        ]
        for col in fire_scale_cols:
            if col in sim.columns:
                sim[col] = sim[col] * fire_mult
    return sim


def score_districts(
    dist_rows: pd.DataFrame,
    smoke_bundle: dict,
    fire_bundle: dict,
) -> pd.DataFrame:
    """Predict Smoke %, Fog %, Fire %, Composite %, and PM2.5 intervals for all districts."""
    smoke_feats = smoke_bundle["feature_names"]
    fire_feats = fire_bundle["feature_names"]

    X_smoke = dist_rows[smoke_feats]
    X_fire = dist_rows[fire_feats]

    smoke_raw = smoke_bundle["xgb_classifier"].predict_proba(X_smoke)[:, 1]
    smoke_prob = apply_platt_calibration(smoke_bundle["platt_calibrator"], smoke_raw)

    fire_raw = fire_bundle["xgb_fire_classifier"].predict_proba(X_fire)[:, 1]
    fire_prob = apply_platt_calibration(fire_bundle["platt_calibrator"], fire_raw)

    pm25_mse = smoke_bundle["xgb_regressor"].predict(X_smoke)
    p10 = smoke_bundle["quantile_regressors"]["p10"].predict(X_smoke)
    p50 = smoke_bundle["quantile_regressors"]["p50"].predict(X_smoke)
    p90 = smoke_bundle["quantile_regressors"]["p90"].predict(X_smoke)
    q_stack = np.sort(np.vstack([p10, p50, p90]), axis=0)

    fog_pct = compute_fog_risk_pct(
        dist_rows["T2M"].to_numpy(dtype=float),
        dist_rows["RH2M"].to_numpy(dtype=float),
        dist_rows["WS10M"].to_numpy(dtype=float),
        dist_rows["PRECTOTCORR"].to_numpy(dtype=float),
    )

    smoke_pct = np.round(smoke_prob * 100.0, 1)
    fire_pct = np.round(fire_prob * 100.0, 1)
    fog_pct_round = np.round(fog_pct, 1)
    composite_pct = np.round(0.45 * smoke_pct + 0.30 * fog_pct_round + 0.25 * fire_pct, 1)

    out = dist_rows[
        [
            "district_id",
            "district",
            "province",
            "centroid_lat",
            "centroid_lon",
            "date",
            "T2M",
            "RH2M",
            "WS10M",
            "PRECTOTCORR",
            "local_veg_fire_count",
            "local_veg_fire_7d_sum",
            "regional_veg_fire_count",
        ]
    ].copy()
    out["smoke_risk_pct"] = smoke_pct
    out["fog_risk_pct"] = fog_pct_round
    out["fire_risk_pct"] = fire_pct
    out["composite_risk_pct"] = composite_pct
    out["pred_pm25"] = np.round(pm25_mse, 1)
    out["pm25_p10"] = np.round(q_stack[0], 1)
    out["pm25_p90"] = np.round(q_stack[2], 1)
    out["uncertainty_tier"] = [assign_risk_tier(float(p)) for p in smoke_prob]
    return out


def risk_value_to_rgba(val: float, max_val: float = 100.0) -> list[int]:
    """Map risk percentage (0..max_val) to a smooth green -> amber -> red RGBA polygon fill."""
    t = float(np.clip(val / max_val, 0.0, 1.0))
    if t < 0.5:
        u = t * 2.0
        r = int(44 + u * (254 - 44))
        g = int(162 + u * (190 - 162))
        b = int(95 + u * (60 - 95))
    else:
        u = (t - 0.5) * 2.0
        r = int(254 + u * (215 - 254))
        g = int(190 + u * (38 - 190))
        b = int(60 + u * (30 - 60))
    return [r, g, b, 195]


def build_colored_choropleth(
    base_geojson: dict,
    scored_df: pd.DataFrame,
    color_col: str,
) -> dict:
    """Attach live/historical predictions and RGBA fill colors to district GeoJSON polygons."""
    max_val = 150.0 if color_col == "pred_pm25" else 100.0
    lookup = scored_df.set_index("district_id").to_dict(orient="index")
    features = []
    for feat in base_geojson["features"]:
        did = str(feat["properties"]["shapeID"])
        if did not in lookup:
            continue
        row = lookup[did]
        new_feat = copy.copy(feat)
        new_feat["properties"] = {
            "district_id": did,
            "district": row["district"],
            "province": row["province"],
            "rank": int(row["rank"]),
            "smoke_risk_pct": float(row["smoke_risk_pct"]),
            "fog_risk_pct": float(row["fog_risk_pct"]),
            "fire_risk_pct": float(row["fire_risk_pct"]),
            "composite_risk_pct": float(row["composite_risk_pct"]),
            "pred_pm25": float(row["pred_pm25"]),
            "uncertainty_tier": str(row["uncertainty_tier"]),
            "local_fires_7d": int(round(float(row["local_veg_fire_7d_sum"]))),
            "fill_color": risk_value_to_rgba(float(row[color_col]), max_val=max_val),
        }
        features.append(new_feat)
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    smoke_full_bundle, smoke_rt_bundle, fire_bundle = load_models()
    districts_df = load_district_data()
    base_geojson = load_district_geojson()
    smoke_summary, fire_summary, ablation_df, shap_df, city_perf_df = load_reports()

    st.title("AgriShield AI — All 126 Pakistan Districts Risk Intelligence")
    st.caption(
        "Live and historical next-day Smoke, Fog, and Fire risk ranking across all 126 Pakistan ADM2 districts "
        "combining VIIRS satellite fires (polygon-clipped via GeoPandas), Open-Meteo / NASA POWER weather, and CAMS indicators."
    )

    # Sidebar controls
    st.sidebar.header("Prediction Mode & Controls")
    mode = st.sidebar.radio(
        "Data Source Mode",
        ["Live Real-Time Forecast (Today -> Tomorrow)", "Historical Explorer (2023–2025)"],
        index=0,
    )

    if mode.startswith("Live") and st.sidebar.button("Refresh Live Feeds"):
        load_realtime_snapshot.clear()
        st.rerun()

    provinces = ["All Pakistan"] + sorted(districts_df["province"].dropna().unique().tolist())
    selected_province = st.sidebar.selectbox("Filter Province / Territory", provinces)

    rank_metric_map = {
        "Composite Risk (%)": "composite_risk_pct",
        "Smoke Risk (%)": "smoke_risk_pct",
        "Fog Risk (%)": "fog_risk_pct",
        "Fire Risk (%)": "fire_risk_pct",
        "Predicted PM2.5 (µg/m³)": "pred_pm25",
    }
    rank_label = st.sidebar.selectbox("Rank & Color Choropleth By", list(rank_metric_map.keys()))
    rank_col = rank_metric_map[rank_label]

    with st.sidebar.expander("What-If Weather & Fire Simulator", expanded=False):
        temp_delta = st.slider("Temperature Shift (°C)", -10.0, 10.0, 0.0, 0.5)
        rh_delta = st.slider("Relative Humidity Shift (%)", -30.0, 30.0, 0.0, 1.0)
        wind_delta = st.slider("Wind Speed Shift (m/s)", -3.0, 4.0, 0.0, 0.2)
        fire_mult = st.slider("Fire Activity Multiplier (×)", 0.0, 3.0, 1.0, 0.1)

    active_smoke_bundle = smoke_full_bundle
    if mode.startswith("Live"):
        try:
            with st.spinner("Fetching live Open-Meteo weather & NASA FIRMS VIIRS fires for 126 districts..."):
                snapshot, rt_meta = load_realtime_snapshot()
            selected_date = rt_meta["reference_date"]
            forecast_label = f"Live Forecast for {rt_meta['forecast_date']} (Obs Date: {rt_meta['reference_date']})"
            if not rt_meta["has_live_aq"]:
                active_smoke_bundle = smoke_rt_bundle
                smoke_mode_label = "Fire+Weather Smoke Model (ROC-AUC 0.959)"
            else:
                smoke_mode_label = "Full Fire+Weather+CAMS Smoke Model (ROC-AUC 0.978)"

            st.success(
                f"**LIVE MODE** ({rt_meta['fetched_at_pkt']}) — **{rt_meta['num_districts']} Districts** | "
                f"Forecasting **{rt_meta['forecast_date']}** | **Weather:** {rt_meta['weather_source']} | "
                f"**Fires:** {rt_meta['fire_source']} | **Smoke Engine:** {smoke_mode_label}"
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Live feed fetch failed ({exc}). Falling back to latest historical snapshot.")
            mode = "Historical Explorer (2023–2025)"

    if not mode.startswith("Live"):
        all_dates = sorted(districts_df["date"].unique())
        default_date = "2024-11-12" if "2024-11-12" in all_dates else all_dates[-1]
        selected_date = st.sidebar.select_slider(
            "Reference Observation Date (predicts next-day t+1 risk)",
            options=all_dates,
            value=default_date,
        )
        forecast_label = f"Forecasting Next-Day Risk from {selected_date}"
        upto_date = districts_df[districts_df["date"] <= selected_date]
        snapshot = upto_date.sort_values("date").groupby("district_id", as_index=False).tail(1).reset_index(drop=True)
        stale_count = int((snapshot["date"] != selected_date).sum())
        if stale_count > 0:
            st.warning(
                f"{stale_count} northern districts lack 2025 CAMS air-quality batches due to API daily limits and are shown using their latest available date (`2024-12-30`)."
            )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Model Definitions**\n"
        "- **Smoke Risk %:** Calibrated XGBoost probability of next-day `PM2.5 >= 55 µg/m³`.\n"
        "- **Fire Risk %:** Calibrated XGBoost probability of `>= 1` VIIRS vegetation fire inside the district next day.\n"
        "- **Fog Risk %:** Meteorological fog/inversion index from dew-point spread (`T2M - Td`), `T2M`, `WS10M`, and rain."
    )

    if selected_province != "All Pakistan":
        snapshot = snapshot[snapshot["province"] == selected_province].reset_index(drop=True)

    sim_snapshot = apply_scenario_overrides(snapshot, temp_delta, rh_delta, wind_delta, fire_mult)
    scored = score_districts(sim_snapshot, active_smoke_bundle, fire_bundle)
    scored = scored.sort_values(rank_col, ascending=False).reset_index(drop=True)
    scored.insert(0, "rank", np.arange(1, len(scored) + 1))

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    top_overall = scored.iloc[0]
    top_smoke = scored.sort_values("smoke_risk_pct", ascending=False).iloc[0]
    top_fog = scored.sort_values("fog_risk_pct", ascending=False).iloc[0]
    top_fire = scored.sort_values("fire_risk_pct", ascending=False).iloc[0]

    k1.metric(f"#1 District ({rank_label})", top_overall["district"], f"{top_overall[rank_col]:.1f} ({top_overall['province']})")
    k2.metric("Highest Smoke Risk", top_smoke["district"], f"{top_smoke['smoke_risk_pct']:.1f}%")
    k3.metric("Highest Fog Risk", top_fog["district"], f"{top_fog['fog_risk_pct']:.1f}%")
    k4.metric("Highest Fire Risk", top_fire["district"], f"{top_fire['fire_risk_pct']:.1f}%")

    tab1, tab2, tab3 = st.tabs(
        [
            "District Ranking Table & Choropleth Map",
            "District Deep-Dive & SHAP Explainability",
            "Model Performance & Source Ablation",
        ]
    )

    with tab1:
        col_map, col_bar = st.columns([1.2, 1.0])
        with col_map:
            st.markdown(f"**Pakistan District Choropleth Map — {rank_label} ({len(scored)} Districts)**")
            choropleth_geojson = build_colored_choropleth(base_geojson, scored, rank_col)
            center_lat = float(scored["centroid_lat"].mean())
            center_lon = float(scored["centroid_lon"].mean())
            zoom_lvl = 4.6 if selected_province == "All Pakistan" else 6.1

            layer = pdk.Layer(
                "GeoJsonLayer",
                data=choropleth_geojson,
                stroked=True,
                filled=True,
                extruded=False,
                get_fill_color="properties.fill_color",
                get_line_color=[35, 35, 35, 140],
                line_width_min_pixels=1,
                pickable=True,
                auto_highlight=True,
            )
            view_state = pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=zoom_lvl, pitch=0)
            tooltip = {
                "html": (
                    "<b>#{rank} {district}</b> ({province})<br/>"
                    "Smoke: <b>{smoke_risk_pct}%</b> | Fog: <b>{fog_risk_pct}%</b> | Fire: <b>{fire_risk_pct}%</b><br/>"
                    "Composite: <b>{composite_risk_pct}%</b> | Pred PM2.5: <b>{pred_pm25} µg/m³</b><br/>"
                    "Tier: {uncertainty_tier} | 7d Fires: {local_fires_7d}"
                ),
                "style": {"backgroundColor": "#1e293b", "color": "white"},
            }
            st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip))

        with col_bar:
            st.markdown("**Top 15 Ranked Districts — Smoke vs Fog vs Fire (%)**")
            top15 = scored.head(15)
            melted = top15.melt(
                id_vars=["district", "rank"],
                value_vars=["smoke_risk_pct", "fog_risk_pct", "fire_risk_pct"],
                var_name="Hazard",
                value_name="Risk (%)",
            )
            melted["Hazard"] = melted["Hazard"].map(
                {
                    "smoke_risk_pct": "Smoke (%)",
                    "fog_risk_pct": "Fog (%)",
                    "fire_risk_pct": "Fire (%)",
                }
            )
            dist_order = top15["district"].tolist()
            chart = (
                alt.Chart(melted)
                .mark_bar()
                .encode(
                    y=alt.Y("district:N", sort=dist_order, title=None),
                    x=alt.X("Risk (%):Q", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color(
                        "Hazard:N",
                        scale=alt.Scale(
                            domain=["Smoke (%)", "Fog (%)", "Fire (%)"],
                            range=["#d95f02", "#386cb0", "#e31a1c"],
                        ),
                    ),
                    yOffset="Hazard:N",
                    tooltip=["district", "Hazard", "Risk (%)"],
                )
                .properties(height=470)
            )
            st.altair_chart(chart, width="stretch")

        st.subheader(f"All Ranked Districts ({len(scored)} Districts — {forecast_label})")
        display_df = scored[
            [
                "rank",
                "district",
                "province",
                "smoke_risk_pct",
                "fog_risk_pct",
                "fire_risk_pct",
                "composite_risk_pct",
                "pred_pm25",
                "pm25_p10",
                "pm25_p90",
                "uncertainty_tier",
                "local_veg_fire_7d_sum",
                "regional_veg_fire_count",
                "T2M",
                "RH2M",
                "WS10M",
            ]
        ].rename(
            columns={
                "rank": "Rank",
                "district": "District",
                "province": "Province",
                "smoke_risk_pct": "Smoke (%)",
                "fog_risk_pct": "Fog (%)",
                "fire_risk_pct": "Fire (%)",
                "composite_risk_pct": "Composite (%)",
                "pred_pm25": "Pred PM2.5 (µg/m³)",
                "pm25_p10": "PM2.5 p10",
                "pm25_p90": "PM2.5 p90",
                "uncertainty_tier": "Uncertainty Tier",
                "local_veg_fire_7d_sum": "District Fires (7d)",
                "regional_veg_fire_count": "Neighbor Fires",
                "T2M": "Temp (°C)",
                "RH2M": "RH (%)",
                "WS10M": "Wind (m/s)",
            }
        )

        st.dataframe(
            display_df,
            width="stretch",
            height=520,
            hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn(format="#%d", width="small"),
                "Smoke (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Fog (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Fire (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Composite (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Pred PM2.5 (µg/m³)": st.column_config.NumberColumn(format="%.1f"),
                "Temp (°C)": st.column_config.NumberColumn(format="%.1f"),
                "RH (%)": st.column_config.NumberColumn(format="%.1f"),
                "Wind (m/s)": st.column_config.NumberColumn(format="%.2f"),
            },
        )

        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download All-District Predictions (CSV)",
            data=csv_bytes,
            file_name=f"agrishield_126_districts_{selected_date}.csv",
            mime="text/csv",
        )

    with tab2:
        st.subheader("District-Level Explainability & Multi-Year Risk Timeline")
        dist_options = scored["district"].tolist()
        default_idx = dist_options.index("Bahawalpur") if "Bahawalpur" in dist_options else 0
        dist_choice = st.selectbox("Select District to Inspect", dist_options, index=default_idx)
        dist_sim_row = sim_snapshot[sim_snapshot["district"] == dist_choice]
        dist_scored = scored[scored["district"] == dist_choice].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Smoke Risk", f"{dist_scored['smoke_risk_pct']:.1f}%", dist_scored["uncertainty_tier"])
        m2.metric("Fog Risk", f"{dist_scored['fog_risk_pct']:.1f}%")
        m3.metric("Fire Risk", f"{dist_scored['fire_risk_pct']:.1f}%")
        m4.metric(
            "Pred PM2.5 (80% Band)",
            f"{dist_scored['pred_pm25']:.1f} µg/m³",
            f"[{dist_scored['pm25_p10']:.1f} – {dist_scored['pm25_p90']:.1f}]",
        )

        smoke_feats = active_smoke_bundle["feature_names"]
        shap_vals = compute_treeshap(active_smoke_bundle["xgb_classifier"], dist_sim_row[smoke_feats])[0]
        shap_local = pd.DataFrame(
            {
                "Feature": smoke_feats,
                "Value": np.round(dist_sim_row[smoke_feats].iloc[0].to_numpy(dtype=float), 3),
                "SHAP Impact (log-odds)": shap_vals,
            }
        )
        shap_local["abs_impact"] = shap_local["SHAP Impact (log-odds)"].abs()
        top_local = shap_local.sort_values("abs_impact", ascending=False).head(10).drop(columns=["abs_impact"])

        c_shap, c_hist = st.columns([1.0, 1.35])
        with c_shap:
            st.markdown(f"**Top Smoke-Risk Drivers for {dist_choice} (TreeSHAP)**")
            shap_chart = (
                alt.Chart(top_local)
                .mark_bar()
                .encode(
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    x=alt.X("SHAP Impact (log-odds):Q"),
                    color=alt.condition(
                        alt.datum["SHAP Impact (log-odds)"] > 0,
                        alt.value("#d95f02"),
                        alt.value("#2b5c8f"),
                    ),
                    tooltip=["Feature", "Value", alt.Tooltip("SHAP Impact (log-odds):Q", format="+.3f")],
                )
                .properties(height=320)
            )
            st.altair_chart(shap_chart, width="stretch")

        with c_hist:
            st.markdown(f"**{dist_choice} Historical Smoke, Fog & Fire Risk (%) Timeline (2023–2025)**")
            dist_hist = districts_df[districts_df["district"] == dist_choice].copy()
            hist_scored = score_districts(dist_hist, smoke_full_bundle, fire_bundle)
            hist_melt = hist_scored.melt(
                id_vars=["date"],
                value_vars=["smoke_risk_pct", "fog_risk_pct", "fire_risk_pct"],
                var_name="Hazard",
                value_name="Risk (%)",
            )
            hist_melt["Hazard"] = hist_melt["Hazard"].map(
                {"smoke_risk_pct": "Smoke %", "fog_risk_pct": "Fog %", "fire_risk_pct": "Fire %"}
            )
            hist_chart = (
                alt.Chart(hist_melt)
                .mark_line(strokeWidth=1.4)
                .encode(
                    x=alt.X("date:T", title="Date"),
                    y=alt.Y("Risk (%):Q", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color(
                        "Hazard:N",
                        scale=alt.Scale(
                            domain=["Smoke %", "Fog %", "Fire %"],
                            range=["#d95f02", "#386cb0", "#e31a1c"],
                        ),
                    ),
                    tooltip=["date:T", "Hazard", "Risk (%)"],
                )
                .properties(height=320)
            )
            st.altair_chart(hist_chart, width="stretch")

    with tab3:
        st.subheader("All-Pakistan Evaluation Benchmarks & Source Ablation")
        c1, c2, c3, c4 = st.columns(4)
        xgb_m = smoke_summary["classification_models"]["xgboost_calibrated"]
        reg_m = smoke_summary["regression_models"]["xgboost_mse"]
        c1.metric("Smoke ROC-AUC (Full)", f"{xgb_m['roc_auc']:.4f}", "Fire+Weather: 0.9588")
        c2.metric("Smoke PM2.5 R² (Full)", f"{reg_m['r2']:.4f}", f"MAE {reg_m['mae']:.2f} µg/m³")
        c3.metric("80% Interval Coverage", f"{smoke_summary['regression_models']['interval_80_empirical_coverage']*100:.1f}%")
        c4.metric("Fire ROC-AUC", f"{fire_summary['roc_auc']:.4f}", f"PR-AUC {fire_summary['pr_auc']:.4f}")

        st.markdown("**Data-Source Ablation Results (262,800 Pakistan Grid-Days)**")
        st.dataframe(ablation_df, width="stretch", hide_index=True)

        st.markdown("**Representative City Benchmarks (Held-Out Test)**")
        st.dataframe(city_perf_df, width="stretch", hide_index=True)

        fig_cols = st.columns(2)
        pak_map_fig = FIGURES_DIR / "pak_01_spatial_risk_maps.png"
        pak_abl_fig = FIGURES_DIR / "pak_04_ablation_and_shap.png"
        if pak_map_fig.exists():
            fig_cols[0].image(str(pak_map_fig), caption="Pakistan 256-Cell Spatial PM2.5 & Fire Map", width="stretch")
        if pak_abl_fig.exists():
            fig_cols[1].image(str(pak_abl_fig), caption="All-Pakistan Data-Source Ablation & TreeSHAP", width="stretch")


if __name__ == "__main__":
    main()
