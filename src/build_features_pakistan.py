"""Build the All-Pakistan grid-day modeling dataset (256 cells x 2023-2025)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_features import ELEVATED_PM25_THRESHOLD, haversine_km

NEIGHBOR_RADIUS_KM = 150.0

PAKISTAN_FEATURE_GROUPS: dict[str, list[str]] = {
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


def build_neighbor_matrix(cells: pd.DataFrame, radius_km: float = NEIGHBOR_RADIUS_KM) -> np.ndarray:
    """Build NxN binary adjacency matrix for cells within radius_km (excluding self)."""
    lats = cells["grid_lat"].to_numpy(dtype=float)
    lons = cells["grid_lon"].to_numpy(dtype=float)
    n = len(cells)
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        dists = haversine_km(lats[i], lons[i], lats, lons)
        adj[i] = ((dists > 0.0) & (dists <= radius_km)).astype(np.float32)
    return adj


def aggregate_pakistan_viirs(
    viirs_df: pd.DataFrame,
    skeleton: pd.DataFrame,
    cells: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate VIIRS hotspots onto (grid_lat, grid_lon, date) + 150 km neighbor rings."""
    df = viirs_df.copy()
    df["grid_lat"] = np.round(df["latitude"] * 2.0) / 2.0
    df["grid_lon"] = np.round(df["longitude"] / 0.625) * 0.625
    df["is_veg"] = (df["type"] == 0).astype(np.float32)
    df["is_static"] = (df["type"] == 2).astype(np.float32)
    df["is_high_conf"] = (df["confidence"] == "h").astype(np.float32)
    df["is_night"] = (df["daynight"] == "N").astype(np.float32)
    df["ti_contrast"] = (df["bright_ti4"] - df["bright_ti5"]).astype(np.float32)

    cell_daily = (
        df.groupby(["grid_lat", "grid_lon", "acq_date"], as_index=False)
        .agg(
            local_veg_fire_count=("is_veg", "sum"),
            local_static_hotspot_count=("is_static", "sum"),
            local_high_conf_count=("is_high_conf", "sum"),
            local_night_fire_count=("is_night", "sum"),
            local_frp_sum=("frp", "sum"),
            local_frp_max=("frp", "max"),
            local_ti_contrast_mean=("ti_contrast", "mean"),
        )
        .rename(columns={"acq_date": "date"})
    )

    merged = skeleton[["grid_lat", "grid_lon", "date"]].merge(
        cell_daily, on=["grid_lat", "grid_lon", "date"], how="left"
    )
    fire_cols = [
        "local_veg_fire_count",
        "local_static_hotspot_count",
        "local_high_conf_count",
        "local_night_fire_count",
        "local_frp_sum",
        "local_frp_max",
        "local_ti_contrast_mean",
    ]
    merged[fire_cols] = merged[fire_cols].fillna(0.0)

    local_total = merged["local_veg_fire_count"] + merged["local_static_hotspot_count"]
    merged["local_veg_share"] = np.where(
        local_total > 0, merged["local_veg_fire_count"] / local_total, 0.0
    )

    # Fast matrix multiply for 150 km surrounding neighbor sums per date
    cell_index = cells[["grid_lat", "grid_lon"]].copy()
    cell_index["cell_id"] = np.arange(len(cell_index))
    merged = merged.merge(cell_index, on=["grid_lat", "grid_lon"], how="left")

    adj = build_neighbor_matrix(cells, NEIGHBOR_RADIUS_KM)
    dates_sorted = np.sort(merged["date"].unique())
    n_dates = len(dates_sorted)
    n_cells = len(cells)

    date_map = {d: idx for idx, d in enumerate(dates_sorted)}
    d_idx = merged["date"].map(date_map).to_numpy()
    c_idx = merged["cell_id"].to_numpy()

    for src_col, dst_col in [
        ("local_veg_fire_count", "regional_veg_fire_count"),
        ("local_static_hotspot_count", "regional_static_hotspot_count"),
        ("local_frp_sum", "regional_frp_sum"),
    ]:
        mat = np.zeros((n_dates, n_cells), dtype=np.float32)
        mat[d_idx, c_idx] = merged[src_col].to_numpy(dtype=np.float32)
        reg_mat = mat @ adj.T
        merged[dst_col] = reg_mat[d_idx, c_idx]

    return merged.drop(columns=["cell_id"])


def build_pakistan_dataset(
    combined_csv: Path,
    cells_csv: Path,
    weather_csv: Path,
    aq_csv: Path,
    output_csv: Path,
) -> pd.DataFrame:
    """Combine VIIRS hotspots, Pakistan gridded weather, and CAMS air quality."""
    cells = pd.read_csv(cells_csv).sort_values(["grid_lat", "grid_lon"]).reset_index(drop=True)
    weather = pd.read_csv(weather_csv)
    aq = pd.read_csv(aq_csv)

    weather["grid_lat"] = np.round(weather["grid_lat"] * 2.0) / 2.0
    weather["grid_lon"] = np.round(weather["grid_lon"] / 0.625) * 0.625
    aq["grid_lat"] = np.round(aq["grid_lat"] * 2.0) / 2.0
    aq["grid_lon"] = np.round(aq["grid_lon"] / 0.625) * 0.625

    base = weather.merge(aq, on=["grid_lat", "grid_lon", "date"], how="inner")
    base = base.sort_values(["grid_lat", "grid_lon", "date"]).reset_index(drop=True)

    viirs = pd.read_csv(
        combined_csv,
        usecols=["latitude", "longitude", "bright_ti4", "bright_ti5", "acq_date", "confidence", "frp", "daynight", "type"],
    )
    fire_daily = aggregate_pakistan_viirs(viirs, base, cells)
    df = base.merge(fire_daily, on=["grid_lat", "grid_lon", "date"], how="inner")
    df = df.sort_values(["grid_lat", "grid_lon", "date"]).reset_index(drop=True)

    # Vectorized within-cell temporal rolling/lag/target features
    grp = df.groupby(["grid_lat", "grid_lon"], sort=False)

    df["local_veg_fire_3d_sum"] = grp["local_veg_fire_count"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["local_frp_3d_sum"] = grp["local_frp_sum"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["regional_veg_fire_3d_sum"] = grp["regional_veg_fire_count"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["regional_frp_3d_sum"] = grp["regional_frp_sum"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["local_veg_fire_7d_sum"] = grp["local_veg_fire_count"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["regional_frp_7d_sum"] = grp["regional_frp_sum"].transform(lambda s: s.rolling(7, min_periods=1).sum())

    dt = pd.to_datetime(df["date"])
    doy = dt.dt.day_of_year.to_numpy(dtype=float)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    df["wind_stagnation_idx"] = 1.0 / (df["WS10M"] + 0.5)
    es = 0.6108 * np.exp((17.27 * df["T2M"]) / (df["T2M"] + 237.3))
    df["vpd_kpa"] = es * (1.0 - np.clip(df["RH2M"], 0.0, 100.0) / 100.0)

    df["temp_delta_1d"] = grp["T2M"].diff().fillna(0.0)
    df["rh_delta_1d"] = grp["RH2M"].diff().fillna(0.0)
    df["rain_3d_sum"] = grp["PRECTOTCORR"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["wind_3d_mean"] = grp["WS10M"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["temp_3d_mean"] = grp["T2M"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    df["co_no2_ratio"] = df["co_mean"] / (df["no2_mean"] + 1.0)
    df["aod_3d_mean"] = grp["aod_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["co_3d_mean"] = grp["co_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["no2_3d_mean"] = grp["no2_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    df["pm2_5_3d_mean"] = grp["pm2_5_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["pm2_5_delta_1d"] = grp["pm2_5_mean"].diff().fillna(0.0)

    df["target_pm25_next1d"] = grp["pm2_5_mean"].shift(-1)
    df = df.dropna(subset=["target_pm25_next1d"]).reset_index(drop=True)
    df["target_elevated_risk"] = (df["target_pm25_next1d"] >= ELEVATED_PM25_THRESHOLD).astype(int)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build All-Pakistan modeling dataset.")
    parser.add_argument("--combined-csv", type=Path, default=Path("combined_data.csv"))
    parser.add_argument("--cells-csv", type=Path, default=Path("data/pakistan_grid_cells.csv"))
    parser.add_argument("--weather-csv", type=Path, default=Path("data/pakistan_weather_grid_daily.csv"))
    parser.add_argument("--aq-csv", type=Path, default=Path("data/pakistan_air_quality_daily.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/pakistan_modeling_dataset.csv"))
    args = parser.parse_args()

    df = build_pakistan_dataset(
        combined_csv=args.combined_csv,
        cells_csv=args.cells_csv,
        weather_csv=args.weather_csv,
        aq_csv=args.aq_csv,
        output_csv=args.output_csv,
    )
    print(
        f"Built {len(df):,} Pakistan grid-day rows across {df[['grid_lat','grid_lon']].drop_duplicates().shape[0]} cells "
        f"({df['date'].min()} to {df['date'].max()}), elevated-risk rate={df['target_elevated_risk'].mean():.3f}"
    )


if __name__ == "__main__":
    main()
