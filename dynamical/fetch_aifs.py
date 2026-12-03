#!/usr/bin/env python3
"""
Download ECMWF AIFS single forecasts from Dynamical Zarr, keep one init per day,
aggregate to daily lead means, rename variables to OceanBench-style names,
and save to Zarr.
Default window: 2025-11-01 to 2026-04-01 (inclusive).
"""
import os
import argparse
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar
from dask.distributed import Client
AIFS_ZARR_URL = "https://data.dynamical.org/ecmwf/aifs-single/forecast/latest.zarr"
HISTORY_DAYS_FOR_LAGS = 3
LEXICON = {
    "temperature_2m": "sotemair",
    "dew_point_temperature_2m": "sod2m",
    "wind_u_10m": "sowinu10",
    "wind_v_10m": "sowinv10",
    "pressure_reduced_to_mean_sea_level": "somslpre",
    "precipitation_surface": "sowaprec",
    "downward_short_wave_radiation_flux_surface": "sosudosw",
    "downward_long_wave_radiation_flux_surface": "sosudolw",
}
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", type=str, default="data", help="Output directory")
    p.add_argument("--url", type=str, default=AIFS_ZARR_URL, help="AIFS forecast zarr URL")
    p.add_argument("--n-workers", type=int, default=8, help="Number of Dask workers")
    p.add_argument("--start", type=str, default="2025-11-01", help="Start date YYYY-MM-DD")
    p.add_argument("--end", type=str, default="2026-04-01", help="End date YYYY-MM-DD")
    p.add_argument(
        "--init-hour",
        type=int,
        default=0,
        help="Initialization hour to keep per day (default: 0 for 00Z)",
    )
    args = p.parse_args()
    os.makedirs(args.base_dir, exist_ok=True)
    zarr_path = os.path.join(args.base_dir, "aifs_forecasts.zarr")
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    client = Client(n_workers=args.n_workers)
    print(f"Dask client: {client}", flush=True)
    print(f"Opening {args.url} ...", flush=True)
    ds = xr.open_zarr(args.url, decode_timedelta=True)
    # Keep only variables in lexicon that exist
    vars_keep = [v for v in LEXICON if v in ds.data_vars]
    missing = sorted(set(LEXICON) - set(vars_keep))
    ds = ds[vars_keep]
    # Select init_time window and one run per day (e.g., 00Z).
    # Include extra history to build negative lead-day lags from prior day-1 forecasts.
    init_times = pd.to_datetime(ds.init_time.values)
    history_start = start - pd.Timedelta(days=HISTORY_DAYS_FOR_LAGS)
    mask_window = (init_times >= history_start) & (init_times <= (end + pd.Timedelta(days=1)))
    init_sel = init_times[mask_window]
    init_sel = pd.DatetimeIndex(init_sel)
    init_sel = init_sel[init_sel.hour == args.init_hour]
    ds = ds.sel(init_time=init_sel.values)
    print(f"Selected {len(init_sel)} init times from {init_sel.min()} to {init_sel.max()}", flush=True)
    # 6-hourly lead_time -> daily lead_time bins in output convention:
    # 0-24h -> +1D, 24-48h -> +2D, ...
    lead_hours = (ds.lead_time.values / np.timedelta64(1, "h")).astype(np.int64)
    daily_lead_time = (lead_hours // 24 + 1).astype("timedelta64[D]")
    ds = ds.assign_coords(daily_lead_time=("lead_time", daily_lead_time))
    print("Computing daily means over lead_time ...", flush=True)
    with ProgressBar():
        ds_daily = ds.groupby("daily_lead_time").mean(dim="lead_time")
    ds_daily = ds_daily.rename(daily_lead_time="lead_time")
    ds_daily = ds_daily.sortby("lead_time")
    # Keep init_time as date; this is the date of lead_time=0D in output convention.
    init_dates = ds_daily.init_time.values.astype("datetime64[D]")
    ds_daily = ds_daily.assign_coords(init_time=init_dates)
    # Add lagged daily means from historical 1-day forecasts:
    # source lead_time=+2D (day-1 forecast) is remapped to 0D and -1D at later init dates.
    day1_source_lead = np.timedelta64(2, "D")
    if day1_source_lead in ds_daily.lead_time.values:
        day1 = ds_daily.sel(lead_time=day1_source_lead, drop=True)
        lag_minus1 = day1.assign_coords(
            init_time=(
                day1.init_time.values.astype("datetime64[D]") + np.timedelta64(2, "D")
            )
        ).expand_dims(lead_time=[np.timedelta64(0, "D")])
        lag_minus2 = day1.assign_coords(
            init_time=(
                day1.init_time.values.astype("datetime64[D]") + np.timedelta64(3, "D")
            )
        ).expand_dims(lead_time=[np.timedelta64(-1, "D")])
        ds_daily = xr.concat([lag_minus2, lag_minus1, ds_daily], dim="lead_time")
    else:
        print("Warning: lead_time=2D not present; skipping 0D/-1D lag construction", flush=True)
    ds_daily = ds_daily.sortby("lead_time")
    # Keep requested output window in init_time convention (first-day window minus 1 day).
    ds_daily = ds_daily.sel(
        init_time=slice(start - pd.Timedelta(days=1), end - pd.Timedelta(days=1))
    )
    # Rename variables to target naming
    ds_daily = ds_daily.rename({k: v for k, v in LEXICON.items() if k in ds_daily.data_vars})
    # Convert Celsius to Kelvin for temp/dewpoint, if present
    if "sotemair" in ds_daily:
        ds_daily["sotemair"] = ds_daily["sotemair"] + 273.15
        ds_daily["sotemair"].attrs["units"] = "K"
    if "sod2m" in ds_daily:
        ds_daily["sod2m"] = ds_daily["sod2m"] + 273.15
        ds_daily["sod2m"].attrs["units"] = "K"
    # Reorder dimensions
    dim_order = ["init_time", "lead_time", "latitude", "longitude"]
    dim_order = [d for d in dim_order if d in ds_daily.dims]
    ds_daily = ds_daily.transpose(*dim_order, ...)
    # Drop housekeeping coords if present
    coords_to_drop = [
        "expected_forecast_length",
        "ingested_forecast_length",
        "valid_time",
        "spatial_ref",
    ]
    coords_to_drop = [c for c in coords_to_drop if c in ds_daily.coords]
    if coords_to_drop:
        ds_daily = ds_daily.drop_vars(coords_to_drop)
    # Chunking
    chunks = {}
    if "init_time" in ds_daily.dims:
        chunks["init_time"] = 1
    if "lead_time" in ds_daily.dims:
        chunks["lead_time"] = 1
    if "latitude" in ds_daily.dims:
        chunks["latitude"] = ds_daily.sizes["latitude"]
    if "longitude" in ds_daily.dims:
        chunks["longitude"] = ds_daily.sizes["longitude"]
    ds_daily = ds_daily.chunk(chunks)
    # Encoding
    encoding = {}
    for var in ds_daily.data_vars:
        var_chunks = tuple(chunks.get(dim, ds_daily.sizes[dim]) for dim in ds_daily[var].dims)
        encoding[var] = {"chunks": var_chunks}
    for coord in ds_daily.coords:
        if coord in ds_daily.dims:
            coord_chunks = tuple(chunks.get(dim, ds_daily.sizes[dim]) for dim in ds_daily[coord].dims)
            encoding[coord] = {"chunks": coord_chunks}
    print(ds_daily, flush=True)
    print(f"Writing to {zarr_path} ...", flush=True)
    with ProgressBar():
        ds_daily.to_zarr(zarr_path, encoding=encoding, mode="w")
    client.close()
    print("Done.", flush=True)
if __name__ == "__main__":
    main()