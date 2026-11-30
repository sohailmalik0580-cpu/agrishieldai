"""Build district-level features for all 126 Pakistan ADM2 districts using GeoPandas."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from build_features import haversine_km
from build_features_pakistan import NEIGHBOR_RADIUS_KM


def build_district_metadata(
    districts_geojson: Path,
    provinces_geojson: Path,
    cells_csv: Path,
    meta_out: Path,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Load 126 district polygons, attach province names, and map each to nearest grid cell."""
    gdf = gpd.read_file(districts_geojson).to_crs("EPSG:4326").copy()
    gdf["district"] = gdf["shapeName"].astype(str).str.strip()
    gdf["district_id"] = gdf["shapeID"].astype(str)

    # Disambiguate duplicate district names if any exist
    dup_counts = gdf.groupby("district").cumcount()
    has_dup = gdf.duplicated("district", keep=False)
    gdf.loc[has_dup, "district"] = (
        gdf.loc[has_dup, "district"] + " (" + (dup_counts.loc[has_dup] + 1).astype(str) + ")"
    )

    rep_pts = gdf.geometry.representative_point()
    gdf["centroid_lat"] = rep_pts.y.to_numpy(dtype=float)
    gdf["centroid_lon"] = rep_pts.x.to_numpy(dtype=float)

    # Spatial join centroids to ADM1 province polygons
    prov_gdf = gpd.read_file(provinces_geojson).to_crs("EPSG:4326")[["shapeName", "geometry"]].rename(
        columns={"shapeName": "province"}
    )
    pts_gdf = gpd.GeoDataFrame(
        gdf[["district_id"]],
        geometry=rep_pts,
        crs="EPSG:4326",
    )
    joined_prov = gpd.sjoin(pts_gdf, prov_gdf, how="left", predicate="within")
    joined_prov = joined_prov.drop_duplicates(subset=["district_id"])
    gdf = gdf.merge(joined_prov[["district_id", "province"]], on="district_id", how="left")

    # Nearest-province fallback if any centroid falls slightly outside simplified ADM1
    missing_prov = gdf["province"].isna()
    if missing_prov.any():
        proj_pts = pts_gdf.loc[missing_prov].to_crs("EPSG:3857")
        proj_prov = prov_gdf.to_crs("EPSG:3857")
        nearest = gpd.sjoin_nearest(proj_pts, proj_prov, how="left")
        nearest = nearest.drop_duplicates(subset=["district_id"])
        prov_map = dict(zip(nearest["district_id"], nearest["province"]))
        gdf.loc[missing_prov, "province"] = gdf.loc[missing_prov, "district_id"].map(prov_map)

    # Map each district centroid to nearest active MERRA-2 grid cell
    cells = pd.read_csv(cells_csv)
    c_lats = cells["grid_lat"].to_numpy(dtype=float)
    c_lons = cells["grid_lon"].to_numpy(dtype=float)

    matched_glat = np.zeros(len(gdf), dtype=float)
    matched_glon = np.zeros(len(gdf), dtype=float)
    for idx, row in gdf.iterrows():
        dists = haversine_km(float(row["centroid_lat"]), float(row["centroid_lon"]), c_lats, c_lons)
        best = int(np.argmin(dists))
        matched_glat[idx] = c_lats[best]
        matched_glon[idx] = c_lons[best]

    gdf["grid_lat"] = matched_glat
    gdf["grid_lon"] = matched_glon

    meta_df = (
        gdf[["district_id", "district", "province", "centroid_lat", "centroid_lon", "grid_lat", "grid_lon"]]
        .sort_values(["province", "district"])
        .reset_index(drop=True)
    )
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_df.to_csv(meta_out, index=False)
    return gdf, meta_df


def build_district_features(
    districts_geojson: Path,
    provinces_geojson: Path,
    cells_csv: Path,
    combined_csv: Path,
    weather_csv: Path,
    aq_csv: Path,
    meta_out: Path,
    features_out: Path,
) -> pd.DataFrame:
    """Spatially aggregate VIIRS fires per district polygon and attach gridded weather & CAMS AQ."""
    dist_gdf, meta_df = build_district_metadata(
        districts_geojson, provinces_geojson, cells_csv, meta_out
    )

    weather = pd.read_csv(weather_csv)
    aq = pd.read_csv(aq_csv)
    weather["grid_lat"] = np.round(weather["grid_lat"] * 2.0) / 2.0
    weather["grid_lon"] = np.round(weather["grid_lon"] / 0.625) * 0.625
    aq["grid_lat"] = np.round(aq["grid_lat"] * 2.0) / 2.0
    aq["grid_lon"] = np.round(aq["grid_lon"] / 0.625) * 0.625

    grid_env = weather.merge(aq, on=["grid_lat", "grid_lon", "date"], how="inner")
    base = meta_df.merge(grid_env, on=["grid_lat", "grid_lon"], how="inner")
    base = base.sort_values(["district_id", "date"]).reset_index(drop=True)

    # Spatial join all 188,666 historical VIIRS hotspots into the 126 district polygons
    viirs = pd.read_csv(
        combined_csv,
        usecols=["latitude", "longitude", "bright_ti4", "bright_ti5", "acq_date", "confidence", "frp", "daynight", "type"],
    )
    viirs["is_veg"] = (viirs["type"] == 0).astype(np.float32)
    viirs["is_static"] = (viirs["type"] == 2).astype(np.float32)
    viirs["is_high_conf"] = (viirs["confidence"] == "h").astype(np.float32)
    viirs["is_night"] = (viirs["daynight"] == "N").astype(np.float32)
    viirs["ti_contrast"] = (viirs["bright_ti4"] - viirs["bright_ti5"]).astype(np.float32)

    pts = gpd.GeoDataFrame(
        viirs[["acq_date", "is_veg", "is_static", "is_high_conf", "is_night", "frp", "ti_contrast"]],
        geometry=gpd.points_from_xy(viirs["longitude"], viirs["latitude"]),
        crs="EPSG:4326",
    )
    joined_fires = gpd.sjoin(
        pts,
        dist_gdf[["district_id", "geometry"]],
        how="inner",
        predicate="within",
    )

    fire_daily = (
        joined_fires.groupby(["district_id", "acq_date"], as_index=False)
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

    df = base.merge(fire_daily, on=["district_id", "date"], how="left")
    zero_cols = [
        "local_veg_fire_count",
        "local_static_hotspot_count",
        "local_high_conf_count",
        "local_night_fire_count",
        "local_frp_sum",
        "local_frp_max",
        "local_ti_contrast_mean",
    ]
    df[zero_cols] = df[zero_cols].fillna(0.0)
    local_total = df["local_veg_fire_count"] + df["local_static_hotspot_count"]
    df["local_veg_share"] = np.where(
        local_total > 0, df["local_veg_fire_count"] / local_total, 0.0
    )

    # 150 km surrounding-district neighbor matrix
    d_list = meta_df["district_id"].tolist()
    d_map = {did: i for i, did in enumerate(d_list)}
    lats = meta_df["centroid_lat"].to_numpy(dtype=float)
    lons = meta_df["centroid_lon"].to_numpy(dtype=float)
    n_dist = len(d_list)
    adj = np.zeros((n_dist, n_dist), dtype=np.float32)
    for i in range(n_dist):
        dists = haversine_km(lats[i], lons[i], lats, lons)
        adj[i] = ((dists > 0.0) & (dists <= NEIGHBOR_RADIUS_KM)).astype(np.float32)

    dates_sorted = np.sort(df["date"].unique())
    date_map = {d: i for i, d in enumerate(dates_sorted)}
    d_idx = df["date"].map(date_map).to_numpy()
    dist_idx = df["district_id"].map(d_map).to_numpy()

    for src_col, dst_col in [
        ("local_veg_fire_count", "regional_veg_fire_count"),
        ("local_static_hotspot_count", "regional_static_hotspot_count"),
        ("local_frp_sum", "regional_frp_sum"),
    ]:
        mat = np.zeros((len(dates_sorted), n_dist), dtype=np.float32)
        mat[d_idx, dist_idx] = df[src_col].to_numpy(dtype=np.float32)
        reg_mat = mat @ adj.T
        df[dst_col] = reg_mat[d_idx, dist_idx]

    df = df.sort_values(["district_id", "date"]).reset_index(drop=True)
    grp = df.groupby("district_id", sort=False)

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

    features_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(features_out, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 126-district Pakistan feature dataset.")
    parser.add_argument("--districts-geojson", type=Path, default=Path("data/pakistan_districts.geojson"))
    parser.add_argument("--provinces-geojson", type=Path, default=Path("data/pakistan_provinces.geojson"))
    parser.add_argument("--cells-csv", type=Path, default=Path("data/pakistan_grid_cells.csv"))
    parser.add_argument("--combined-csv", type=Path, default=Path("combined_data.csv"))
    parser.add_argument("--weather-csv", type=Path, default=Path("data/pakistan_weather_grid_daily.csv"))
    parser.add_argument("--aq-csv", type=Path, default=Path("data/pakistan_air_quality_daily.csv"))
    parser.add_argument("--meta-out", type=Path, default=Path("data/pakistan_districts_metadata.csv"))
    parser.add_argument("--features-out", type=Path, default=Path("data/pakistan_districts_features.parquet"))
    args = parser.parse_args()

    df = build_district_features(
        districts_geojson=args.districts_geojson,
        provinces_geojson=args.provinces_geojson,
        cells_csv=args.cells_csv,
        combined_csv=args.combined_csv,
        weather_csv=args.weather_csv,
        aq_csv=args.aq_csv,
        meta_out=args.meta_out,
        features_out=args.features_out,
    )
    print(
        f"Built {len(df):,} district-day rows across {df['district_id'].nunique()} districts "
        f"({df['date'].min()} to {df['date'].max()}) -> {args.features_out}"
    )


if __name__ == "__main__":
    main()
