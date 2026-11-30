"""Real-time weather, NASA FIRMS satellite fire, and CAMS air-quality fetcher for all 126 Pakistan districts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from build_features import haversine_km
from build_features_pakistan import NEIGHBOR_RADIUS_KM

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FIRMS_FEEDS = [
    (
        "NASA FIRMS NOAA-20 VIIRS (24h+7d)",
        [
            "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv",
            "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_24h.csv",
        ],
    ),
    (
        "NASA FIRMS NOAA-21 VIIRS (24h+7d)",
        [
            "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_South_Asia_7d.csv",
            "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_South_Asia_24h.csv",
        ],
    ),
]


def fetch_live_weather_locations(locations: pd.DataFrame, batch_size: int = 63) -> tuple[pd.DataFrame, str]:
    """Fetch past 7 days + today + tomorrow hourly weather for all districts in batches."""
    rows = []
    for start in range(0, len(locations), batch_size):
        chunk = locations.iloc[start : start + batch_size]
        lats = ",".join(f"{v:.4f}" for v in chunk["centroid_lat"])
        lons = ",".join(f"{v:.4f}" for v in chunk["centroid_lon"])
        resp = requests.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lats,
                "longitude": lons,
                "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                "wind_speed_unit": "ms",
                "past_days": 7,
                "forecast_days": 2,
                "timezone": "Asia/Karachi",
            },
            timeout=35,
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list):
            items = [items]

        for (_, loc_row), item in zip(chunk.iterrows(), items):
            hourly = pd.DataFrame(item["hourly"])
            hourly["date"] = hourly["time"].str.slice(0, 10)
            daily = (
                hourly.groupby("date", as_index=False)
                .agg(
                    T2M=("temperature_2m", "mean"),
                    RH2M=("relative_humidity_2m", "mean"),
                    WS10M=("wind_speed_10m", "mean"),
                    PRECTOTCORR=("precipitation", "sum"),
                )
                .sort_values("date")
            )
            daily["district_id"] = loc_row["district_id"]
            daily["district"] = loc_row["district"]
            daily["grid_lat"] = loc_row["grid_lat"]
            daily["grid_lon"] = loc_row["grid_lon"]
            rows.append(daily)

    return pd.concat(rows, ignore_index=True), "Open-Meteo Live Forecast (Asia/Karachi)"


def fetch_live_fires() -> tuple[pd.DataFrame, str]:
    """Fetch 24h + 7d active VIIRS hotspots across Pakistan from NASA FIRMS NRT feeds."""
    for label, urls in FIRMS_FEEDS:
        try:
            frames = []
            for url in urls:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                df_part = pd.read_csv(io.StringIO(resp.text))
                if not df_part.empty:
                    frames.append(df_part)
            if not frames:
                continue
            raw = pd.concat(frames, ignore_index=True).drop_duplicates(
                subset=["latitude", "longitude", "acq_date", "acq_time"]
            )
            pak = raw[
                (raw["latitude"] >= 23.5)
                & (raw["latitude"] <= 37.0)
                & (raw["longitude"] >= 60.5)
                & (raw["longitude"] <= 77.0)
            ].copy()
            pak["conf_code"] = pak["confidence"].astype(str).str.lower().str.slice(0, 1)
            pak["ti_contrast"] = pak["bright_ti4"] - pak["bright_ti5"]
            return pak, f"{label} ({len(pak):,} Pakistan hotspots)"
        except Exception:  # noqa: BLE001
            continue

    empty = pd.DataFrame(
        columns=["latitude", "longitude", "acq_date", "conf_code", "frp", "daynight", "ti_contrast"]
    )
    return empty, "NASA FIRMS Unavailable (0 live hotspots)"


def fetch_live_air_quality_locations(
    locations: pd.DataFrame,
    batch_size: int = 63,
) -> tuple[pd.DataFrame | None, str]:
    """Attempt live 7-day CAMS air-quality fetch for all districts; return None if rate-limited."""
    try:
        frames = []
        for start in range(0, len(locations), batch_size):
            chunk = locations.iloc[start : start + batch_size]
            lats = ",".join(f"{v:.4f}" for v in chunk["centroid_lat"])
            lons = ",".join(f"{v:.4f}" for v in chunk["centroid_lon"])
            resp = requests.get(
                OPEN_METEO_AQ_URL,
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "hourly": "pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,aerosol_optical_depth",
                    "past_days": 7,
                    "forecast_days": 1,
                    "timezone": "Asia/Karachi",
                },
                timeout=35,
            )
            if resp.status_code == 429:
                return None, "CAMS Air-Quality API quota active (using Fire+Weather model)"
            resp.raise_for_status()
            items = resp.json()
            if not isinstance(items, list):
                items = [items]

            for (_, loc_row), item in zip(chunk.iterrows(), items):
                hourly = pd.DataFrame(item["hourly"])
                hourly["date"] = hourly["time"].str.slice(0, 10)
                daily = (
                    hourly.groupby("date", as_index=False)
                    .agg(
                        pm2_5_mean=("pm2_5", "mean"),
                        pm2_5_max=("pm2_5", "max"),
                        pm10_mean=("pm10", "mean"),
                        co_mean=("carbon_monoxide", "mean"),
                        co_max=("carbon_monoxide", "max"),
                        no2_mean=("nitrogen_dioxide", "mean"),
                        no2_max=("nitrogen_dioxide", "max"),
                        aod_mean=("aerosol_optical_depth", "mean"),
                        aod_max=("aerosol_optical_depth", "max"),
                    )
                )
                daily["district_id"] = loc_row["district_id"]
                frames.append(daily)
        return pd.concat(frames, ignore_index=True), "Open-Meteo Live CAMS Air Quality"
    except Exception:  # noqa: BLE001
        return None, "CAMS Air-Quality unavailable (using Fire+Weather model)"


def build_realtime_district_features(
    meta_csv: Path = Path("data/pakistan_districts_metadata.csv"),
    districts_geojson: Path = Path("data/pakistan_districts.geojson"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build today's live feature rows for all 126 Pakistan ADM2 districts."""
    meta_df = pd.read_csv(meta_csv)
    dist_gdf = gpd.read_file(districts_geojson).to_crs("EPSG:4326")[["shapeID", "geometry"]].rename(
        columns={"shapeID": "district_id"}
    )
    dist_gdf["district_id"] = dist_gdf["district_id"].astype(str)

    weather_df, weather_src = fetch_live_weather_locations(meta_df)
    fires_df, fire_src = fetch_live_fires()
    aq_df, aq_src = fetch_live_air_quality_locations(meta_df)

    today_str = (datetime.now(timezone.utc) + timedelta(hours=5)).strftime("%Y-%m-%d")
    avail_dates = sorted(d for d in weather_df["date"].unique() if d <= today_str)
    ref_date = avail_dates[-1]
    forecast_date = (datetime.strptime(ref_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    weather_df = weather_df[weather_df["date"] <= ref_date].copy()

    if not fires_df.empty:
        fires_df = fires_df[fires_df["acq_date"] <= ref_date].copy()
        fires_df["is_high"] = (fires_df["conf_code"] == "h").astype(float)
        fires_df["is_night"] = (fires_df["daynight"] == "N").astype(float)
        fires_df["is_veg"] = 1.0

        pts = gpd.GeoDataFrame(
            fires_df[["acq_date", "is_veg", "is_high", "is_night", "frp", "ti_contrast"]],
            geometry=gpd.points_from_xy(fires_df["longitude"], fires_df["latitude"]),
            crs="EPSG:4326",
        )
        joined = gpd.sjoin(pts, dist_gdf, how="inner", predicate="within")
        cell_fires = (
            joined.groupby(["district_id", "acq_date"], as_index=False)
            .agg(
                local_veg_fire_count=("is_veg", "sum"),
                local_high_conf_count=("is_high", "sum"),
                local_night_fire_count=("is_night", "sum"),
                local_frp_sum=("frp", "sum"),
                local_frp_max=("frp", "max"),
                local_ti_contrast_mean=("ti_contrast", "mean"),
            )
            .rename(columns={"acq_date": "date"})
        )
        cell_fires["local_static_hotspot_count"] = 0.0
    else:
        cell_fires = pd.DataFrame(
            columns=[
                "district_id", "date",
                "local_veg_fire_count", "local_static_hotspot_count",
                "local_high_conf_count", "local_night_fire_count",
                "local_frp_sum", "local_frp_max", "local_ti_contrast_mean",
            ]
        )

    merged = weather_df.merge(cell_fires, on=["district_id", "date"], how="left")
    zero_cols = [
        "local_veg_fire_count", "local_static_hotspot_count",
        "local_high_conf_count", "local_night_fire_count",
        "local_frp_sum", "local_frp_max", "local_ti_contrast_mean",
    ]
    merged[zero_cols] = merged[zero_cols].fillna(0.0)
    merged["local_veg_share"] = np.where(merged["local_veg_fire_count"] > 0, 1.0, 0.0)

    # 150 km surrounding-district neighbor matrix
    d_list = meta_df["district_id"].astype(str).tolist()
    d_map = {did: i for i, did in enumerate(d_list)}
    lats = meta_df["centroid_lat"].to_numpy(dtype=float)
    lons = meta_df["centroid_lon"].to_numpy(dtype=float)
    n_dist = len(d_list)
    adj = np.zeros((n_dist, n_dist), dtype=np.float32)
    for i in range(n_dist):
        dists = haversine_km(lats[i], lons[i], lats, lons)
        adj[i] = ((dists > 0.0) & (dists <= NEIGHBOR_RADIUS_KM)).astype(np.float32)

    dates_sorted = np.sort(merged["date"].unique())
    date_map = {d: i for i, d in enumerate(dates_sorted)}
    d_idx = merged["date"].map(date_map).to_numpy()
    dist_idx = merged["district_id"].astype(str).map(d_map).to_numpy()

    for src_col, dst_col in [
        ("local_veg_fire_count", "regional_veg_fire_count"),
        ("local_frp_sum", "regional_frp_sum"),
    ]:
        mat = np.zeros((len(dates_sorted), n_dist), dtype=np.float32)
        mat[d_idx, dist_idx] = merged[src_col].to_numpy(dtype=np.float32)
        reg_mat = mat @ adj.T
        merged[dst_col] = reg_mat[d_idx, dist_idx]
    merged["regional_static_hotspot_count"] = 0.0

    merged = merged.sort_values(["district_id", "date"]).reset_index(drop=True)
    grp = merged.groupby("district_id", sort=False)

    merged["local_veg_fire_3d_sum"] = grp["local_veg_fire_count"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    merged["local_frp_3d_sum"] = grp["local_frp_sum"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    merged["regional_veg_fire_3d_sum"] = grp["regional_veg_fire_count"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    merged["regional_frp_3d_sum"] = grp["regional_frp_sum"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    merged["local_veg_fire_7d_sum"] = grp["local_veg_fire_count"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    merged["regional_frp_7d_sum"] = grp["regional_frp_sum"].transform(lambda s: s.rolling(7, min_periods=1).sum())

    dt = pd.to_datetime(merged["date"])
    doy = dt.dt.day_of_year.to_numpy(dtype=float)
    merged["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    merged["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    merged["wind_stagnation_idx"] = 1.0 / (merged["WS10M"] + 0.5)
    es = 0.6108 * np.exp((17.27 * merged["T2M"]) / (merged["T2M"] + 237.3))
    merged["vpd_kpa"] = es * (1.0 - np.clip(merged["RH2M"], 0.0, 100.0) / 100.0)

    merged["temp_delta_1d"] = grp["T2M"].diff().fillna(0.0)
    merged["rh_delta_1d"] = grp["RH2M"].diff().fillna(0.0)
    merged["rain_3d_sum"] = grp["PRECTOTCORR"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    merged["wind_3d_mean"] = grp["WS10M"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    merged["temp_3d_mean"] = grp["T2M"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    has_live_aq = aq_df is not None and not aq_df.empty
    if has_live_aq:
        merged = merged.merge(aq_df, on=["district_id", "date"], how="left")
        grp_aq = merged.groupby("district_id", sort=False)
        merged["co_no2_ratio"] = merged["co_mean"] / (merged["no2_mean"] + 1.0)
        merged["aod_3d_mean"] = grp_aq["aod_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        merged["co_3d_mean"] = grp_aq["co_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        merged["no2_3d_mean"] = grp_aq["no2_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        merged["pm2_5_3d_mean"] = grp_aq["pm2_5_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        merged["pm2_5_delta_1d"] = grp_aq["pm2_5_mean"].diff().fillna(0.0)

    latest = merged[merged["date"] == ref_date].merge(
        meta_df[["district_id", "province", "centroid_lat", "centroid_lon"]],
        on="district_id",
        how="left",
    )
    if has_live_aq and latest["pm2_5_mean"].isna().any():
        has_live_aq = False
        aq_src = "CAMS Air-Quality incomplete for today (using Fire+Weather model)"

    meta = {
        "reference_date": ref_date,
        "forecast_date": forecast_date,
        "weather_source": weather_src,
        "fire_source": fire_src,
        "aq_source": aq_src,
        "has_live_aq": bool(has_live_aq),
        "num_districts": int(latest["district_id"].nunique()),
        "fetched_at_pkt": (datetime.now(timezone.utc) + timedelta(hours=5)).strftime("%Y-%m-%d %H:%M PKT"),
    }
    return latest.reset_index(drop=True), meta
