"""
Fetch GLO12 nowcasts from the OceanBench bucket and regrid them to 1/4°, keeping the
last two days of each weekly file (t-1 and t0 for initialization).

Reads the bucket directly (no oceanbench package needed). Each weekly store
`glo12_rg_1d-m_nwct_R{YYYYMMDD}.zarr` holds 7 daily means ending the day before the
R date (e.g. R20240103 -> 2023-12-27 .. 2024-01-02) with one zarr group per variable.
Available R dates: weekly Wednesdays 2023-01-04 .. 2025-12-31.

Processing matches the old fetch_oceanbench_inputs.py + regrid_global_analysis.py chain:
6 depth levels, time floored to the day, ice clipped, NaNs inside the ocean filled
with 0, bilinear interp to the 1/4° grid. The ocean mask is taken from the nowcast's
own NaN pattern (zos for 2-D variables, thetao for 3-D variables).

Output is appended week by week, so an interrupted run can be restarted and will
skip weeks already written.
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import xarray as xr
import zarr
import fsspec
import dask

BASE_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/additionnal-data/GLO12"
TARGET_DEPTHS = [0, 47, 92, 222, 318, 541]  # m
TARGET_VARS = ["thetao", "so", "uo", "vo", "zos", "siconc", "sithick"]
LAT_1_4 = np.arange(-80.0, 90.0, 0.25)    # (680,)
LON_1_4 = np.arange(-180.0, 180.0, 0.25)  # (1440,)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--start", default="2024-01-03", help="First R date, a Wednesday (default: %(default)s)")
parser.add_argument("--end", default="2024-12-25", help="Last R date, a Wednesday (default: %(default)s)")
parser.add_argument("--days-per-week", type=int, default=2, help="Last N days kept from each weekly file (default: %(default)s)")
parser.add_argument("--out-dir", default="data")
parser.add_argument("--out-name", default="glo12_nowcasts_2day_1_4.zarr")
parser.add_argument("--num-workers", type=int, default=4)
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, args.out_name)
r_dates = pd.date_range(args.start, args.end, freq="7D")
assert all(d.dayofweek == 2 for d in r_dates), "R dates must be Wednesdays"


def open_week(r_date):
    """Open the last `days_per_week` days of one weekly store at native resolution."""
    mapper = fsspec.get_mapper(f"{BASE_URL}/glo12_rg_1d-m_nwct_R{r_date:%Y%m%d}.zarr")
    groups = set(zarr.open_consolidated(mapper, mode="r").group_keys())
    missing = [v for v in TARGET_VARS if v not in groups]
    if missing:
        raise KeyError(f"R{r_date:%Y%m%d}: missing variables {missing}")
    ds = xr.merge(
        [xr.open_zarr(mapper, group=v, chunks={})[[v]] for v in TARGET_VARS],
        compat="override", join="override", combine_attrs="override",
    )
    ds = ds.isel(time=~ds.indexes["time"].duplicated()).sortby("time")
    ds = ds.isel(time=slice(-args.days_per_week, None))
    ds["time"] = ds["time"].dt.floor("D")

    # sanity check: kept days should be the ones right before the R date
    expected = (r_date.normalize() - pd.to_timedelta(np.arange(args.days_per_week, 0, -1), "D")).values
    if not np.array_equal(ds.time.values, expected):
        raise ValueError(f"R{r_date:%Y%m%d}: unexpected times {ds.time.values}, expected {expected}")

    depths = ds.depth.values
    idx = sorted(set(int(np.argmin(np.abs(depths - z))) for z in TARGET_DEPTHS))
    ds = ds.isel(depth=idx)
    return ds.assign_coords(depth=np.round(ds.depth.values).astype(int))


def regrid(ds):
    """Clip ice, fill NaNs inside the ocean with 0, interpolate to 1/4°."""
    ds = ds.load()
    ocean_2d = ds["zos"].notnull()
    ocean_3d = ds["thetao"].notnull()
    ds["siconc"] = ds["siconc"].clip(min=0.0, max=1.0)
    ds["sithick"] = ds["sithick"].clip(min=0.0)
    for v in ds.data_vars:
        mask = ocean_3d if "depth" in ds[v].dims else ocean_2d
        ds[v] = ds[v].fillna(0.0).where(mask)
    return ds.interp(latitude=LAT_1_4, longitude=LON_1_4)


done = set()
if os.path.exists(out_path):
    done = set(pd.DatetimeIndex(xr.open_zarr(out_path).time.values))
    print(f"{out_path} exists with {len(done)} times; resuming", flush=True)

for i, r_date in enumerate(r_dates):
    t0 = time.time()
    ds = open_week(r_date)
    days = pd.DatetimeIndex(ds.time.values)
    if all(d in done for d in days):
        print(f"[{i+1}/{len(r_dates)}] R{r_date:%Y%m%d} already written, skipping", flush=True)
        continue
    if any(d in done for d in days):
        raise RuntimeError(f"R{r_date:%Y%m%d}: partially written ({list(days)}); fix output manually")

    print(f"[{i+1}/{len(r_dates)}] R{r_date:%Y%m%d} -> {[str(d.date()) for d in days]}", flush=True)
    with dask.config.set(scheduler="threads", num_workers=args.num_workers):
        ds = regrid(ds)
    ds = ds.chunk({"time": 1, "depth": -1, "latitude": -1, "longitude": -1})
    for v in ds.variables:
        ds[v].encoding = {}
    if not os.path.exists(out_path):
        ds.to_zarr(out_path, mode="w", consolidated=True)
    else:
        ds.to_zarr(out_path, append_dim="time", consolidated=True)
    done.update(days)
    print(f"    done in {time.time() - t0:.0f} s", flush=True)

print(xr.open_zarr(out_path), flush=True)
print(f"  -> {out_path}")
