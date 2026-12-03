
# Fetch GFS data from dynamical.org

Requires zarr v3, hence its own subproject.

```
pdm install
```

Run `pdm run python fetch_gfs.py` to download 15-day GFS forecasts with first day Wednesdays of 2024.

Then export the zarr v3 to netcdf using `pdm run python zarr_to_netcdf.py` to use in `ocean-data` with zarr v2.

You can specify output directories for the data as it fits. Also num workers are by default 8.

# ECMWF IFS ENS forcing for neural-lam

`fetch_ecmwf_forecasts.py` builds `data/ecmwf_ens_forecasts.zarr` (ensemble mean) and
`data/ecmwf_ens_ctrl_forecasts.zarr` (control) from the dynamical.org IFS ENS archive, with the
same layout and ERA5-style regridding as `ifs_analysis_forecasts_v2.zarr` (Tuesday inits), with leads
-1..14 (`--max-lead`, default 14). See "Forecast evaluation v2" in the main README. The output is written as zarr v2. Run with `sbatch submit/fetch_ecmwf_forecasts.sh` from the
repo root (uses `venvs/dynamical`: icechunk, zarr>=3, xarray, scipy, dask).
