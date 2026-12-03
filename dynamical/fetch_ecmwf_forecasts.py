#!/usr/bin/env python3
"""
Build ECMWF IFS ENS forcing stores for neural-lam / mllam-data-prep from the dynamical.org
archive (ECMWF IFS ENS forecast, 15 day, 0.25 degree, 00Z runs, 51 members):

  data/ecmwf_ens_forecasts.zarr       ensemble mean (51 members)
  data/ecmwf_ens_ctrl_forecasts.zarr  control member (member 0)

Layout matches ifs_analysis_forecasts_v2.zarr: dims (lead_time, init_time, latitude, longitude),
init_time = Tuesdays, lead_time = -1..14 days (--max-lead), float32, zarr v2 so the zarr-2 envs can read it.

Each lead is the daily mean over the calendar day init_time + lead:
  lead -1   : day 0 of the Monday 00Z run    (initial state, day before init)
  lead 0    : day 0 of the Tuesday 00Z run   (initial state, init day)
  lead 1..14: days 1..14 of the Tuesday 00Z run (the run ends at 360 h, so 14 is the maximum)
Instantaneous fields average the steps inside the day (3-hourly up to day 6, then 6-hourly);
radiation and precipitation are stored as averages over the preceding step, so the daily mean
averages the steps ending in (day start, day end].

Processing then matches the ERA5 training forcing (regrid_era5.py): longitude in the raw ERA5
0..359.75 convention, then lon to -180..180, sort, roll, bilinear interp to the mask grid,
ocean mask. Temperatures are converted to K; units then match ERA5 (W m-2, kg m-2 s-1, Pa, m s-1).

Requires zarr v3 + icechunk (venvs/dynamical). Output is appended per init_time, so an
interrupted run can be restarted.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BUCKET = "dynamical-ecmwf-ifs-ens"
PREFIX = "ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk"

# dynamical name -> final name (same as regrid_era5.py / regrid_ifs.py)
LEXICON = {
    "temperature_2m": "sotemair",
    "dew_point_temperature_2m": "sod2m",
    "wind_u_10m": "sowinu10",
    "wind_v_10m": "sowinv10",
    "pressure_reduced_to_mean_sea_level": "somslpre",
    "downward_short_wave_radiation_flux_surface": "sosudosw",
    "downward_long_wave_radiation_flux_surface": "sosudolw",
    "precipitation_surface": "sowaprec",
}
AVG_VARS = {"downward_short_wave_radiation_flux_surface", "downward_long_wave_radiation_flux_surface",
            "precipitation_surface"}
CELSIUS_VARS = {"temperature_2m", "dew_point_temperature_2m"}
TILE = 320  # dynamical shard size in lat/lon

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--start", default="2024-01-02", help="First init (Tuesday)")
parser.add_argument("--end", default="2024-12-24", help="Last init (Tuesday)")
parser.add_argument("--inits", nargs="*", default=None, help="Explicit init dates (overrides start/end)")
parser.add_argument("--mask", default=str(DATA / "global_analysis_mask_1_4.zarr"))
parser.add_argument("--out-mean", default=str(DATA / "ecmwf_ens_forecasts.zarr"))
parser.add_argument("--out-ctrl", default=str(DATA / "ecmwf_ens_ctrl_forecasts.zarr"))
parser.add_argument("--max-lead", type=int, default=14, help="Last lead day (<= 14, runs end at 360 h)")
parser.add_argument("--num-workers", type=int, default=12, help="Parallel shard downloads (~2 GB RAM each)")
args = parser.parse_args()
assert 0 <= args.max_lead <= 14, "the 360 h runs cover whole days 0..14 only"
LEADS = np.arange(-1, args.max_lead + 1)

inits = pd.DatetimeIndex(args.inits) if args.inits else pd.date_range(args.start, args.end, freq="W-TUE")
assert len(inits) and all(t.dayofweek == 1 for t in inits), "init times must be Tuesdays"

repo = icechunk.Repository.open(icechunk.s3_storage(bucket=BUCKET, prefix=PREFIX, region="us-west-2", anonymous=True))
src = xr.open_zarr(repo.readonly_session("main").store, chunks=None)
lead_h = (src.lead_time.values / np.timedelta64(1, "h")).astype(int)
NLAT, NLON = src.sizes["latitude"], src.sizes["longitude"]
TILES = [(slice(i, i + TILE), slice(j, j + TILE)) for i in range(0, NLAT, TILE) for j in range(0, NLON, TILE)]
available = set(pd.DatetimeIndex(src.init_time.values))


def day_steps(var, day):
    """Indices of the lead_time steps belonging to run day `day`."""
    if var in AVG_VARS:  # value at step h is the mean over (h - dt, h]
        return np.nonzero((lead_h > 24 * day) & (lead_h <= 24 * (day + 1)))[0]
    return np.nonzero((lead_h >= 24 * day) & (lead_h < 24 * (day + 1)))[0]


def load_tile(var, run, tile, retries=6):
    for attempt in range(retries):
        try:
            return src[var].sel(init_time=run).isel(latitude=tile[0], longitude=tile[1]).values
        except Exception as e:  # transient network errors
            if attempt == retries - 1:
                raise
            print(f"    {var} {run:%Y-%m-%d} tile {tile}: {type(e).__name__}: {e}; retry {attempt + 1}", flush=True)
            time.sleep(10 * 2 ** attempt)


def process_init(t):
    """Native 0.25 deg daily means for one init: {name: (2[mean, ctrl], lead, lat, lon)}."""
    out = {LEXICON[v]: np.full((2, len(LEADS), NLAT, NLON), np.nan, np.float32) for v in LEXICON}
    # (run, run days, output lead indices): Monday run day 0 -> lead -1, Tuesday run days 0..max_lead -> leads 0..max_lead
    runs = [(t - pd.Timedelta(days=1), [0], [0]), (t, list(range(args.max_lead + 1)), list(range(1, args.max_lead + 2)))]

    def task(job):
        var, (run, days, idx), tile = job
        x = load_tile(var, run, tile)  # (lead_time, member, lat, lon)
        for d, k in zip(days, idx):
            steps = x[day_steps(var, d)]
            out[LEXICON[var]][0, k, tile[0], tile[1]] = np.nanmean(steps, axis=1).mean(axis=0)
            out[LEXICON[var]][1, k, tile[0], tile[1]] = steps[:, 0].mean(axis=0)

    jobs = [(v, r, tl) for v in LEXICON for r in runs for tl in TILES]
    with ThreadPoolExecutor(args.num_workers) as ex:
        list(ex.map(task, jobs))
    for v in CELSIUS_VARS:
        out[LEXICON[v]] += 273.15
    return out


mask = xr.open_zarr(args.mask)
mask_2d = mask.thetao.isel(depth=0).astype(bool).load().drop_vars("depth", errors="ignore")


def training_regrid(ds):
    """Same steps as regrid_era5.py (input in the raw ERA5 0..359.75 longitude convention)."""
    lon_new = np.where(ds["longitude"] > 180, ds["longitude"] - 360, ds["longitude"])
    ds = ds.assign_coords(longitude=lon_new).sortby("latitude").sortby("longitude")
    ds = ds.roll(longitude=-1, roll_coords=True)
    lon_vals = np.array(ds.longitude.values, dtype=np.float64)
    lon_vals[0] = -180.0
    ds = ds.assign_coords(longitude=lon_vals)
    ds_r = ds.interp(latitude=mask.latitude, longitude=mask.longitude)
    for var in ds_r.data_vars:
        ds_r[var] = ds_r[var].where(mask_2d)
    return ds_r


def write(ds, path):
    ds = ds.transpose("lead_time", "init_time", "latitude", "longitude").astype(np.float32)
    ds = ds.chunk({"init_time": 1, "lead_time": 1, "latitude": -1, "longitude": -1})
    for v in ds.variables:
        ds[v].encoding = {}
    # explicit time encodings, readable by the older xarray/zarr-2 envs
    ds["init_time"].encoding = {"units": "hours since 1970-01-01 00:00:00", "calendar": "proleptic_gregorian", "dtype": "int64"}
    ds["lead_time"].encoding = {"units": "hours", "dtype": "int64"}
    if not os.path.exists(path):
        ds.to_zarr(path, mode="w", consolidated=True, zarr_format=2)
    else:
        ds.to_zarr(path, append_dim="init_time", consolidated=True, zarr_format=2)


stores = {"ensmean": args.out_mean, "control": args.out_ctrl}
done = {}
for name, path in stores.items():
    done[name] = set(pd.DatetimeIndex(xr.open_zarr(path).init_time.values)) if os.path.exists(path) else set()
    if done[name]:
        print(f"{path} exists with {len(done[name])} inits; resuming", flush=True)

attrs = {
    "source": f"dynamical.org ECMWF IFS ENS forecast 15 day 0.25 deg (s3://{BUCKET}/{PREFIX}), CC-BY-4.0",
    "lead_-1": "day 0 of the Monday 00Z run (daily mean)",
    "lead_0_max": f"days 0..{args.max_lead} of the Tuesday 00Z run (daily means)",
    "regrid": "same steps as regrid_era5.py",
}
ocean = mask_2d.values

for n, t in enumerate(inits):
    todo = [k for k in stores if t not in done[k]]
    if not todo:
        print(f"[{n+1}/{len(inits)}] {t.date()} already written, skipping", flush=True)
        continue
    missing = {t, t - pd.Timedelta(days=1)} - available
    assert not missing, f"runs not in the archive: {sorted(missing)}"
    t0 = time.time()
    out = process_init(t)

    ds = xr.Dataset(
        {v: (("member", "lead_time", "latitude", "longitude"), a) for v, a in out.items()},
        coords={"member": list(stores), "lead_time": LEADS.astype("timedelta64[D]").astype("timedelta64[ns]"),
                "latitude": src.latitude.values, "longitude": src.longitude.values},
    )
    ds = ds.assign_coords(longitude=ds.longitude % 360).sortby("longitude")  # raw ERA5 convention
    ds_r = training_regrid(ds).expand_dims(init_time=[np.datetime64(t, "ns")])

    for k in todo:
        d = ds_r.sel(member=k, drop=True)
        bad = {v: int((np.isnan(d[v].values) & ocean).sum()) for v in d.data_vars}
        bad = {v: c for v, c in bad.items() if c}
        if bad:
            print(f"    WARNING {k} {t.date()}: NaN at ocean points {bad}", flush=True)
        d.attrs = {**attrs, "member": "ensemble mean of 51 members" if k == "ensmean" else "control (member 0)"}
        write(d, stores[k])
        done[k].add(t)
    print(f"[{n+1}/{len(inits)}] {t.date()} written in {time.time() - t0:.0f} s", flush=True)

for path in stores.values():
    print(xr.open_zarr(path), flush=True)
