"""Build the Bahawalpur daily modeling dataset from VIIRS, weather, and CAMS air quality."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BAHAWALPUR_LAT = 29.3956
BAHAWALPUR_LON = 71.6836
LOCAL_RADIUS_KM = 80.0
REGIONAL_RADIUS_KM = 300.0
ELEVATED_PM25_THRESHOLD = 55.0

FEATURE_GROUPS: dict[str, list[str]] = {
    "fire": [
        "local_veg_fire_count",
        "local_static_hotspot_count",
        "local_high_conf_count",
        "local_night_fire_count",
        "local_frp_sum",
        "local_frp_max",
        "local_ti_contrast_mean",
        "local_veg_share",
        "regional_veg_fire_count",
        "regional_static_hotspot_count",
        "regional_frp_sum",
        "local_veg_fire_3d_sum",
        "local_frp_3d_sum",
        "regional_veg_fire_3d_sum",
        "regional_frp_3d_sum",
        "local_veg_fire_7d_sum",
        "regional_frp_7d_sum",
    ],
    "weather": [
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
    ],
    "atmospheric": [
        "aod_mean",
        "aod_max",
        "co_mean",
        "co_max",
        "no2_mean",
        "no2_max",
        "co_no2_ratio",
        "aod_3d_mean",
        "co_3d_mean",
        "no2_3d_mean",
    ],
    "persistence": [
        "pm2_5_mean",
        "pm2_5_max",
        "pm10_mean",
        "pm2_5_3d_mean",
        "pm2_5_delta_1d",
    ],
}


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in km from a reference point to coordinate arrays."""
    earth_r = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_r * np.arcsin(np.sqrt(a))


def aggregate_viirs_daily(viirs_df: pd.DataFrame, all_dates: pd.Series) -> pd.DataFrame:
    """Aggregate VIIRS hotspots into local Bahawalpur and regional Punjab daily features."""
    df = viirs_df.copy()
    df["dist_km"] = haversine_km(
        BAHAWALPUR_LAT,
        BAHAWALPUR_LON,
        df["latitude"].to_numpy(dtype=float),
        df["longitude"].to_numpy(dtype=float),
    )
    df = df[df["dist_km"] <= REGIONAL_RADIUS_KM].copy()
    df["is_local"] = df["dist_km"] <= LOCAL_RADIUS_KM
    df["is_veg"] = df["type"] == 0
    df["is_static"] = df["type"] == 2
    df["is_high_conf"] = df["confidence"] == "h"
    df["is_night"] = df["daynight"] == "N"
    df["ti_contrast"] = df["bright_ti4"] - df["bright_ti5"]

    local = df[df["is_local"]]
    regional = df[~df["is_local"]]

    local_daily = local.groupby("acq_date").agg(
        local_veg_fire_count=("is_veg", "sum"),
        local_static_hotspot_count=("is_static", "sum"),
        local_high_conf_count=("is_high_conf", "sum"),
        local_night_fire_count=("is_night", "sum"),
        local_frp_sum=("frp", "sum"),
        local_frp_max=("frp", "max"),
        local_ti_contrast_mean=("ti_contrast", "mean"),
    )

    regional_daily = regional.groupby("acq_date").agg(
        regional_veg_fire_count=("is_veg", "sum"),
        regional_static_hotspot_count=("is_static", "sum"),
        regional_frp_sum=("frp", "sum"),
    )

    base = pd.DataFrame({"date": all_dates})
    merged = (
        base.merge(local_daily, left_on="date", right_index=True, how="left")
        .merge(regional_daily, left_on="date", right_index=True, how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )

    zero_fill_cols = [
        "local_veg_fire_count",
        "local_static_hotspot_count",
        "local_high_conf_count",
        "local_night_fire_count",
        "local_frp_sum",
        "local_frp_max",
        "local_ti_contrast_mean",
        "regional_veg_fire_count",
        "regional_static_hotspot_count",
        "regional_frp_sum",
    ]
    merged[zero_fill_cols] = merged[zero_fill_cols].fillna(0.0)

    local_total = merged["local_veg_fire_count"] + merged["local_static_hotspot_count"]
    merged["local_veg_share"] = np.where(
        local_total > 0, merged["local_veg_fire_count"] / local_total, 0.0
    )

    merged["local_veg_fire_3d_sum"] = merged["local_veg_fire_count"].rolling(3, min_periods=1).sum()
    merged["local_frp_3d_sum"] = merged["local_frp_sum"].rolling(3, min_periods=1).sum()
    merged["regional_veg_fire_3d_sum"] = merged["regional_veg_fire_count"].rolling(3, min_periods=1).sum()
    merged["regional_frp_3d_sum"] = merged["regional_frp_sum"].rolling(3, min_periods=1).sum()
    merged["local_veg_fire_7d_sum"] = merged["local_veg_fire_count"].rolling(7, min_periods=1).sum()
    merged["regional_frp_7d_sum"] = merged["regional_frp_sum"].rolling(7, min_periods=1).sum()
    return merged


def add_weather_and_atmospheric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer meteorological dispersion, dryness, and atmospheric tracer features."""
    out = df.sort_values("date").reset_index(drop=True)
    dt = pd.to_datetime(out["date"])
    doy = dt.dt.day_of_year.to_numpy(dtype=float)

    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Atmospheric stagnation and vapor pressure deficit (drying/burning potential)
    out["wind_stagnation_idx"] = 1.0 / (out["WS10M"] + 0.5)
    es = 0.6108 * np.exp((17.27 * out["T2M"]) / (out["T2M"] + 237.3))
    out["vpd_kpa"] = es * (1.0 - np.clip(out["RH2M"], 0.0, 100.0) / 100.0)

    out["temp_delta_1d"] = out["T2M"].diff().fillna(0.0)
    out["rh_delta_1d"] = out["RH2M"].diff().fillna(0.0)
    out["rain_3d_sum"] = out["PRECTOTCORR"].rolling(3, min_periods=1).sum()
    out["wind_3d_mean"] = out["WS10M"].rolling(3, min_periods=1).mean()
    out["temp_3d_mean"] = out["T2M"].rolling(3, min_periods=1).mean()

    # Biomass burning emits relatively high CO vs urban/traffic NO2
    out["co_no2_ratio"] = out["co_mean"] / (out["no2_mean"] + 1.0)
    out["aod_3d_mean"] = out["aod_mean"].rolling(3, min_periods=1).mean()
    out["co_3d_mean"] = out["co_mean"].rolling(3, min_periods=1).mean()
    out["no2_3d_mean"] = out["no2_mean"].rolling(3, min_periods=1).mean()

    out["pm2_5_3d_mean"] = out["pm2_5_mean"].rolling(3, min_periods=1).mean()
    out["pm2_5_delta_1d"] = out["pm2_5_mean"].diff().fillna(0.0)

    # Strictly causal next-day targets
    out["target_pm25_next1d"] = out["pm2_5_mean"].shift(-1)
    out["target_elevated_risk"] = (out["target_pm25_next1d"] >= ELEVATED_PM25_THRESHOLD).astype("float")

    return out.dropna(subset=["target_pm25_next1d"]).reset_index(drop=True)


def build_modeling_dataset(
    combined_csv: Path,
    weather_csv: Path,
    air_quality_csv: Path,
    output_csv: Path,
) -> pd.DataFrame:
    """Combine VIIRS hotspots, Bahawalpur weather, and CAMS air quality into daily features."""
    viirs = pd.read_csv(
        combined_csv,
        usecols=["latitude", "longitude", "bright_ti4", "bright_ti5", "acq_date", "confidence", "frp", "daynight", "type"],
    )
    weather = pd.read_csv(weather_csv).sort_values("date").reset_index(drop=True)
    aq = pd.read_csv(air_quality_csv).sort_values("date").reset_index(drop=True)

    fire_daily = aggregate_viirs_daily(viirs, weather["date"])
    merged = (
        weather.merge(fire_daily, on="date", how="inner")
        .merge(aq, on="date", how="inner")
    )
    dataset = add_weather_and_atmospheric_features(merged)
    dataset["target_elevated_risk"] = dataset["target_elevated_risk"].astype(int)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_csv, index=False)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Bahawalpur ML feature dataset.")
    parser.add_argument("--combined-csv", type=Path, default=Path("combined_data.csv"))
    parser.add_argument("--weather-csv", type=Path, default=Path("bahawalpur_weather.csv"))
    parser.add_argument("--air-quality-csv", type=Path, default=Path("data/bahawalpur_air_quality_daily.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/bahawalpur_modeling_dataset.csv"))
    args = parser.parse_args()

    df = build_modeling_dataset(
        combined_csv=args.combined_csv,
        weather_csv=args.weather_csv,
        air_quality_csv=args.air_quality_csv,
        output_csv=args.output_csv,
    )
    pos_rate = df["target_elevated_risk"].mean()
    print(f"Built {len(df)} modeling rows ({df['date'].min()} to {df['date'].max()}), elevated-risk rate={pos_rate:.3f}")


if __name__ == "__main__":
    main()
