"""Fetch daily CAMS atmospheric and air-quality indicators for Bahawalpur district."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
BAHAWALPUR_LAT = 29.39
BAHAWALPUR_LON = 71.68
HOURLY_VARS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "aerosol_optical_depth",
]


def aggregate_hourly_to_daily(payload: dict) -> pd.DataFrame:
    """Convert Open-Meteo hourly air-quality JSON payload to daily summary features."""
    hourly = pd.DataFrame(payload["hourly"])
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
        .sort_values("date")
        .reset_index(drop=True)
    )
    return daily


def fetch_bahawalpur_air_quality(
    start_date: str = "2023-01-01",
    end_date: str = "2025-12-31",
    cache_json: Path | None = None,
) -> pd.DataFrame:
    """Fetch hourly CAMS air-quality data from Open-Meteo or load cached JSON."""
    if cache_json is not None and cache_json.exists():
        with cache_json.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return aggregate_hourly_to_daily(payload)

    params = {
        "latitude": BAHAWALPUR_LAT,
        "longitude": BAHAWALPUR_LON,
        "hourly": ",".join(HOURLY_VARS),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "Asia/Karachi",
    }
    resp = requests.get(OPEN_METEO_AQ_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    if cache_json is not None:
        cache_json.parent.mkdir(parents=True, exist_ok=True)
        with cache_json.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    return aggregate_hourly_to_daily(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Bahawalpur daily air-quality CSV.")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--cache-json", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/bahawalpur_air_quality_daily.csv"),
    )
    args = parser.parse_args()

    daily = fetch_bahawalpur_air_quality(
        start_date=args.start_date,
        end_date=args.end_date,
        cache_json=args.cache_json,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.output, index=False)
    print(f"Saved {len(daily)} daily air-quality rows to {args.output}")


if __name__ == "__main__":
    main()
