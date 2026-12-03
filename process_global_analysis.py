#!/usr/bin/env python3
"""
Build global_analysis_forecasts_v2.zarr (init_time x lead_time -1..14 days):
  lead -1, 0 : GLO12 nowcasts (Monday, Tuesday) from glo12_nowcasts_2day_1_4.zarr
  lead 1..14 : GLO12 analysis (ground truth); the ECMWF ENS forcing ends at +14, so this
               supports 10-day and 14-day neural-lam rollouts (ar_steps_eval 10 / 14)
init_time = the Tuesdays in the nowcast store. Written as float32.
"""
from pathlib import Path
import numpy as np
import xarray as xr
import dask
from dask.diagnostics import ProgressBar

DATA_DIR = Path("data")
OUT_PATH = DATA_DIR / "global_analysis_forecasts_v2.zarr"

ds_analysis = xr.open_zarr(DATA_DIR / "global_analysis_data_1_4.zarr")
ds_nowcast  = xr.open_zarr(DATA_DIR / "glo12_nowcasts_2day_1_4.zarr")

init_times = ds_nowcast["time"].values[ds_nowcast["time"].dt.dayofweek.values == 1]  # Tuesdays
lead_time  = np.arange(-1, 15).astype("timedelta64[D]").astype("timedelta64[ns]")  # end exclusive: leads -1..14

init_da = xr.DataArray(init_times, dims="init_time", coords={"init_time": init_times})
lead_da = xr.DataArray(lead_time,  dims="lead_time", coords={"lead_time": lead_time})
valid_time = init_da + lead_da

is_init = lead_da <= np.timedelta64(0, "D")
ds_now = ds_nowcast.sel(time=valid_time.sel(lead_time=is_init)).drop_vars("time")
ds_ana = ds_analysis.sel(time=valid_time.sel(lead_time=~is_init)).drop_vars("time")
ds_out = xr.concat([ds_now, ds_ana], dim="lead_time", data_vars="all", coords="minimal", compat="override")

ds_out = ds_out.assign_coords(time=valid_time).sortby(["init_time", "lead_time"]).astype(np.float32)
ds_out = ds_out.transpose("lead_time", "init_time", ...)  # same dim order as the previous store
ds_out = ds_out.chunk({"init_time": 1, "lead_time": 1, "depth": -1, "latitude": -1, "longitude": -1})
for v in ds_out.variables:
    ds_out[v].encoding = {}

print(ds_out, flush=True)
with dask.config.set(scheduler="threads", num_workers=10):
    with ProgressBar():
        ds_out.to_zarr(OUT_PATH, mode="w", consolidated=True)

print(f"Saved to {OUT_PATH}")
