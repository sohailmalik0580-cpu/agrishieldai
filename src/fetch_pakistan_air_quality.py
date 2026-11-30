"""Fetch 2023-2025 CAMS air-quality data for all Pakistan grid cells from Open-Meteo."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
HOURLY_VARS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "aerosol_optical_depth",
]


def parse_batch_payload(
    payload: list[dict] | dict,
    batch_cells: list[tuple[float, float]],
) -> pd.DataFrame:
    """Convert Open-Meteo multi-coordinate JSON payload into daily aggregated rows."""
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(batch_cells):
        raise ValueError(f"Expected {len(batch_cells)} items in response, got {len(items)}")

    frames = []
    for (glat, glon), item in zip(batch_cells, items):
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
        daily.insert(0, "grid_lon", glon)
        daily.insert(0, "grid_lat", glat)
        frames.append(daily)

    return pd.concat(frames, ignore_index=True)


def fetch_batch(
    batch_idx: int,
    year: int,
    batch_cells: list[tuple[float, float]],
    cache_dir: Path,
) -> Path:
    """Fetch one batch of coordinates for one year, caching aggregated daily CSV."""
    out_path = cache_dir / f"aq_batch_{batch_idx:02d}_{year}.csv"
    if out_path.exists() and out_path.stat().st_size > 100:
        return out_path

    lats = ",".join(f"{la:.4f}" for la, _ in batch_cells)
    lons = ",".join(f"{lo:.4f}" for _, lo in batch_cells)
    params = {
        "latitude": lats,
        "longitude": lons,
        "hourly": ",".join(HOURLY_VARS),
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "timezone": "Asia/Karachi",
    }

    last_err: Exception | None = None
    for attempt in range(1, 5):
        try:
            resp = requests.get(OPEN_METEO_AQ_URL, params=params, timeout=150)
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit() and int(retry_after) > 300:
                    raise RuntimeError(
                        f"Open-Meteo daily quota exceeded (Retry-After={retry_after}s). Try again after reset."
                    )
                wait_s = int(retry_after) + 2 if (retry_after and retry_after.isdigit()) else 30 * attempt
                last_err = RuntimeError(f"HTTP 429 rate limited (waiting {wait_s}s)")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            df = parse_batch_payload(resp.json(), batch_cells)
            tmp_path = out_path.with_suffix(".tmp")
            df.to_csv(tmp_path, index=False)
            tmp_path.replace(out_path)
            return out_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(4 * attempt)

    raise RuntimeError(f"Failed batch {batch_idx} year {year}: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Pakistan-wide daily CAMS air quality.")
    parser.add_argument("--cells-csv", type=Path, default=Path("data/pakistan_grid_cells.csv"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(r"C:\Users\sohai\.gemini\antigravity\brain\f37c2c00-5958-4e49-83e8-32c8aafd1b06\scratch\aq_batches"),
    )
    parser.add_argument("--output", type=Path, default=Path("data/pakistan_air_quality_daily.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--use-cached-only",
        action="store_true",
        help="Consolidate already-cached batch CSVs without making network requests.",
    )
    args = parser.parse_args()

    cells_df = pd.read_csv(args.cells_csv)
    coords = list(zip(cells_df["grid_lat"].astype(float), cells_df["grid_lon"].astype(float)))
    batches = [coords[i : i + args.batch_size] for i in range(0, len(coords), args.batch_size)]
    years = [2023, 2024, 2025]

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if args.use_cached_only:
        done_paths = sorted(args.cache_dir.glob("aq_batch_*.csv"))
        print(f"Using {len(done_paths)} cached batch files from {args.cache_dir}", flush=True)
    else:
        tasks = [(b_idx, y, batch) for y in years for b_idx, batch in enumerate(batches)]
        print(f"Total Open-Meteo batch jobs: {len(tasks)} ({len(coords)} grid cells, {len(years)} years)", flush=True)

        done_paths = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(fetch_batch, b_idx, y, batch, args.cache_dir): (b_idx, y)
                for b_idx, y, batch in tasks
            }
            for i, fut in enumerate(as_completed(futures), start=1):
                done_paths.append(fut.result())
                if i % 6 == 0 or i == len(tasks):
                    print(f"Completed {i} / {len(tasks)} batches", flush=True)

    all_df = pd.concat((pd.read_csv(p) for p in sorted(done_paths)), ignore_index=True)
    all_df = (
        all_df.drop_duplicates(subset=["grid_lat", "grid_lon", "date"])
        .sort_values(["grid_lat", "grid_lon", "date"])
        .reset_index(drop=True)
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(args.output, index=False)
    nulls = int(all_df.isna().sum().sum())
    print(
        f"Saved {len(all_df):,} daily air-quality rows ({all_df['date'].min()} to {all_df['date'].max()}, nulls={nulls}) "
        f"to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
