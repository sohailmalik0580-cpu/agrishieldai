"""Build or fetch Pakistan-wide daily weather grid (T2M, RH2M, WS10M, PRECTOTCORR) by lat/lon."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

NASA_POWER_REGIONAL_URL = "https://power.larc.nasa.gov/api/temporal/daily/regional"
PARAMS = ["T2M", "RH2M", "WS10M", "PRECTOTCORR"]
REGIONAL_TILES = [
    {"name": "SW", "lat_min": 24.0, "lat_max": 30.0, "lon_min": 61.0, "lon_max": 68.5},
    {"name": "SE", "lat_min": 24.0, "lat_max": 30.0, "lon_min": 68.75, "lon_max": 76.5},
    {"name": "NW", "lat_min": 30.5, "lat_max": 36.5, "lon_min": 61.0, "lon_max": 68.5},
    {"name": "NE", "lat_min": 30.5, "lat_max": 36.5, "lon_min": 68.75, "lon_max": 76.5},
]
EXTRA_PAKISTAN_CELLS = [
    (35.5, 75.625),  # Skardu / Baltistan
]


def get_pakistan_grid_cells(combined_csv: Path) -> pd.DataFrame:
    """Identify all active Pakistan MERRA-2 0.5 x 0.625 grid cells from VIIRS + key gaps."""
    viirs = pd.read_csv(combined_csv, usecols=["latitude", "longitude"])
    viirs["grid_lat"] = np.round(viirs["latitude"] * 2.0) / 2.0
    viirs["grid_lon"] = np.round(viirs["longitude"] / 0.625) * 0.625

    cells = (
        viirs.groupby(["grid_lat", "grid_lon"], as_index=False)
        .size()
        .rename(columns={"size": "viirs_total_hotspots"})
    )

    existing = set(zip(cells["grid_lat"], cells["grid_lon"]))
    extras = [
        {"grid_lat": la, "grid_lon": lo, "viirs_total_hotspots": 0}
        for la, lo in EXTRA_PAKISTAN_CELLS
        if (la, lo) not in existing
    ]
    if extras:
        cells = pd.concat([cells, pd.DataFrame(extras)], ignore_index=True)

    return cells.sort_values(["grid_lat", "grid_lon"]).reset_index(drop=True)


def parse_power_regional_csv(text: str, param: str) -> pd.DataFrame:
    """Parse NASA POWER Regional CSV text into (grid_lat, grid_lon, date, <param>)."""
    marker = f"LAT,LON,YEAR,DOY,{param}"
    idx = text.find(marker)
    if idx == -1:
        raise ValueError(f"Expected header '{marker}' not found in POWER CSV response.")
    df = pd.read_csv(io.StringIO(text[idx:]))
    dates = pd.to_datetime(df["YEAR"].astype(str) + df["DOY"].astype(str).str.zfill(3), format="%Y%j")
    df["date"] = dates.dt.strftime("%Y-%m-%d")
    df = df.rename(columns={"LAT": "grid_lat", "LON": "grid_lon"})
    return df[["grid_lat", "grid_lon", "date", param]]


def load_or_fetch_weather_tiles(tiles_dir: Path, years: list[int]) -> pd.DataFrame:
    """Load cached NASA POWER regional CSV tiles or download missing tiles from NASA POWER."""
    tiles_dir.mkdir(parents=True, exist_ok=True)
    param_frames: dict[str, list[pd.DataFrame]] = {p: [] for p in PARAMS}

    for p in PARAMS:
        for y in years:
            for t in REGIONAL_TILES:
                fpath = tiles_dir / f"{p}_{y}_{t['name']}.csv"
                if fpath.exists():
                    text = fpath.read_text(encoding="utf-8")
                else:
                    resp = requests.get(
                        NASA_POWER_REGIONAL_URL,
                        params={
                            "parameters": p,
                            "community": "AG",
                            "latitude-min": t["lat_min"],
                            "latitude-max": t["lat_max"],
                            "longitude-min": t["lon_min"],
                            "longitude-max": t["lon_max"],
                            "start": f"{y}0101",
                            "end": f"{y}1231",
                            "format": "CSV",
                        },
                        timeout=90,
                    )
                    resp.raise_for_status()
                    text = resp.text
                    fpath.write_text(text, encoding="utf-8")
                    time.sleep(0.5)
                param_frames[p].append(parse_power_regional_csv(text, p))

    merged: pd.DataFrame | None = None
    for p in PARAMS:
        p_df = pd.concat(param_frames[p], ignore_index=True)
        if merged is None:
            merged = p_df
        else:
            merged = merged.merge(p_df, on=["grid_lat", "grid_lon", "date"], how="inner")

    assert merged is not None
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Pakistan-wide daily weather by grid lat/lon.")
    parser.add_argument("--combined-csv", type=Path, default=Path("combined_data.csv"))
    parser.add_argument(
        "--tiles-dir",
        type=Path,
        default=Path(r"C:\Users\sohai\.gemini\antigravity\brain\f37c2c00-5958-4e49-83e8-32c8aafd1b06\scratch\weather_tiles"),
    )
    parser.add_argument("--cells-output", type=Path, default=Path("data/pakistan_grid_cells.csv"))
    parser.add_argument("--weather-output", type=Path, default=Path("data/pakistan_weather_grid_daily.csv"))
    args = parser.parse_args()

    cells = get_pakistan_grid_cells(args.combined_csv)
    args.cells_output.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.cells_output, index=False)

    weather_all = load_or_fetch_weather_tiles(args.tiles_dir, [2023, 2024, 2025])
    # Snap float keys cleanly before filtering to Pakistan cells
    weather_all["grid_lat"] = np.round(weather_all["grid_lat"] * 2.0) / 2.0
    weather_all["grid_lon"] = np.round(weather_all["grid_lon"] / 0.625) * 0.625

    pak_weather = weather_all.merge(cells[["grid_lat", "grid_lon"]], on=["grid_lat", "grid_lon"], how="inner")
    pak_weather = pak_weather.sort_values(["grid_lat", "grid_lon", "date"]).reset_index(drop=True)

    args.weather_output.parent.mkdir(parents=True, exist_ok=True)
    pak_weather.to_csv(args.weather_output, index=False)
    print(f"Saved {len(cells)} Pakistan grid cells to {args.cells_output}")
    print(
        f"Saved {len(pak_weather):,} daily weather rows ({pak_weather['date'].min()} to {pak_weather['date'].max()}) "
        f"to {args.weather_output}"
    )


if __name__ == "__main__":
    main()
