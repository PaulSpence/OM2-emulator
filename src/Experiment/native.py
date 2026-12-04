"""
The native emulator: ACCESS-OM2's ocean replaced at its own 1.5-hourly step, trained while the rerun is running.

ACCESS-OM2 (1 deg, cycle 6's config) steps its ocean, its sea ice and their coupling every 5400 s, 16 times a day.
The rerun saves, from 1970, every field the ocean exchanges, at every step (the Ocean emulator session's spec). The
native emulator mimics the model step for step:

    the state      at the end of every step: column heat and salt content, SST, SSS, surface u, v
    the coupler    every step, on the emulator's state at the end of the step before, exactly as libaccessom2 and
                   CICE feed MOM: the JRA55-do record of the step (libaccessom2 HOLDS each 3-hourly record over both
                   1.5-h steps it covers: step k of a day takes the day's record k // 2, see jra_record), the sea ice
                   of the step, MOM's salinity restoring
    the columns    in flux form, X(s) = X(s-1) + 5400 F(s) + transport: F(s) is the heat or salt flux MOM applied
                   in step s, so the ocean totals follow the fluxes exactly, step by step, as they do in ACCESS-OM2
                   (checked on the rerun's test output: the global heat content changes by 5400 x the step's
                   net_sfc_heating + frazil to 9e-5 rms). The second column is SALT content, the quantity MOM
                   conserves (freshwater content would need each column's mass, which MOM does not save exactly).

The rerun's files (the Ocean emulator session's final table, tested on Jan 1959): outputNNN/ocean/
ocean_step_snap__YYYY_MM.nc (snapshots) and ocean_step_flux__YYYY_MM.nc (the step's fluxes, with time_bounds,
and aice: the ice fraction MOM received for the step; CICE's own per-step history ran its ranks out of memory). How
their stamps pair with the steps (RERUN_NAMES), measured on that test:
    snapshots       stamped at the end of a step, but holding the content at its START (the heat budget closes only
                    with that pairing): the state at the end of step k is the record stamped at the end of step k+1
    fluxes, aice    stamped at the step's centre
MOM's time axis is decoded proleptic Gregorian (decoded with its "GREGORIAN" attribute it is 2 days early).

The rerun's fields at the 1.5-h output frequency are one step each: a "mean" over the interval is the value applied
in that step. Averaged fields are stamped at the step's centre, snapshots at its end; records are matched to steps
by those stamps (RerunYear), not by their position, so it does not matter how they are grouped into files.

The data arrives a model year at a time (watch_and_pull), each year is turned into one memory-mappable file of
physical values (ingest_year), the normalisation is fitted once on the first FIT_YEARS and then frozen (fit_
normalisation), and every new year starts a training increment from the last checkpoint (native_train.py).

Grid: everything at the 69,809 ocean cells of the 300 x 360 grid (the monthly data's mask), as daily.py.
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .coupler import _records_sum, _records_sum_compiled, salinity_restoring

STEP_SECONDS = 5400.0
STEPS_PER_DAY = 16
DAY_SECONDS = 86400.0
CP0 = 3992.10322329649    # J/kg/K, MOM5's heat capacity (the monthly data's ocean_heat_content_2d)
S_REF = 35.0              # psu
GRAV = 9.80616            # m/s2, MOM5
SURFACE_STD_FLOOR = 0.5   # the surface std is never below this fraction of its annual rms (as daily.py)
FIT_YEARS = (1970, 1974)  # the normalisation is fitted on these and then frozen: the data arrives year by year
FIRST_YEAR = 1970

RERUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/rerun")             # the 1.5-h output, one folder per year
NATIVE_CACHE = Path("/scratch/pawsey0364/txs156/OM2-emulator/native")     # ingested years, normalisation, runs
GADI_ARCHIVE = "txs156@gadi-dm.nci.org.au:/scratch/v46/txs156/access-om2/archive/1deg_jra55_iaf_omip2_cycle6_rerun"

STATE = ["ocean_heat_content_2d", "ocean_salt_content_2d", "sst", "sss", "u_surf", "v_surf"]
COLUMNS = [0, 1]
SURFACE = [2, 3, 4, 5]
FLUXES = ["heat", "freshwater", "tau_x", "tau_y", "salt"]   # W/m2, kg/m2/s, N/m2, N/m2, psu kg/m2/s: into the ocean
COLUMN_FLUXES = [0, 4]                                    # the fluxes of the two columns: heat, salt
SURFACE_FOR_COUPLER = [2, 4, 5, 3]                        # SST, u, v (the bulk formulae), SSS (the restoring)

# The rerun's variables: name in its files, and where the record of step k is stamped, in steps from the year's start
# (measured on the rerun's test output, see the module docstring).
SNAPSHOT, STEP_VALUE = 2.0, 0.5
# The rerun's last year: its last state would be stamped on 1 January of the next, which the rerun never reaches, so
# its last day is left out (ingested as 364 days).
LAST_RERUN_YEAR = 2018
RERUN_NAMES = {
    "temp_int_rhodz": ("temp_int_rhodz", SNAPSHOT, False),        # degC kg/m2 (Conservative temperature), double
    "salt_int_rhodz": ("salt_int_rhodz", SNAPSHOT, False),        # psu kg/m2, double
    "sst": ("surface_temp", SNAPSHOT, False),                     # K (Conservative temperature)
    "sss": ("surface_salt", SNAPSHOT, False),
    "usurf": ("usurf", SNAPSHOT, True),
    "vsurf": ("vsurf", SNAPSHOT, True),
    "sfc_hflux_coupler": ("sfc_hflux_coupler", STEP_VALUE, False),
    "sfc_hflux_pme": ("sfc_hflux_pme", STEP_VALUE, False),
    "sfc_hflux_from_runoff": ("sfc_hflux_from_runoff", STEP_VALUE, False),
    "frazil_3d_int_z": ("frazil_3d_int_z", STEP_VALUE, False),
    "pme_river": ("pme_river", STEP_VALUE, False),
    "sfc_salt_flux_coupler": ("sfc_salt_flux_coupler", STEP_VALUE, False),   # the ice's salt (kg/m2/s)
    "sfc_salt_flux_restore": ("sfc_salt_flux_restore", STEP_VALUE, False),
    "tau_x": ("tau_x", STEP_VALUE, True),
    "tau_y": ("tau_y", STEP_VALUE, True),
    "aice": ("aice", STEP_VALUE, False),                         # m2/m2, the fraction MOM received
}
# Only these files: the standard daily and monthly output next to them uses some of the same variable names.
STEP_FILES = ["ocean_step_snap__*.nc", "ocean_step_flux__*.nc"]
HEAT_PARTS = ["sfc_hflux_coupler", "sfc_hflux_pme", "sfc_hflux_from_runoff", "frazil_3d_int_z"]


# =========================================================================================================
# Time
# =========================================================================================================

def steps_in_year(year):
    return STEPS_PER_DAY * (366 if pd.Timestamp(year, 1, 1).is_leap_year else 365)


def ingested_steps(year):
    """Steps of a year in its ingested files: the whole year, but LAST_RERUN_YEAR a day short."""
    return steps_in_year(year) - (STEPS_PER_DAY if year == LAST_RERUN_YEAR else 0)


def year_start_step(year):
    """Global step index of a year's first step: steps since 1970-01-01 00:00 (every index below is global)."""
    return STEPS_PER_DAY * (pd.Timestamp(year, 1, 1) - pd.Timestamp(FIRST_YEAR, 1, 1)).days


def step_year(steps):
    """(..,) global steps -> their years (numpy)."""
    days = np.asarray(steps) // STEPS_PER_DAY
    return (np.datetime64(f"{FIRST_YEAR}-01-01") + days.astype("timedelta64[D]")).astype("datetime64[Y]").astype(int) + 1970


def jra_record(steps, month_starts):
    """
    The JRA55-do record libaccessom2 applies in each step: it holds each 3-hourly record over both 1.5-h steps it
    covers (2,920 forcing updates a year, at 00, 03, ... Z), so step k of a day takes the day's record k // 2.
    Returns (month index into the weather cache, record within that month), both like `steps`.

    month_starts: (M,) global step index of the first step of every month of the weather cache.
    """
    steps = torch.as_tensor(steps)
    month = torch.searchsorted(month_starts, steps, right=True) - 1
    return month, (steps - month_starts[month]) // 2


def basis(steps):
    """
    (.., N_BASIS) float64: the functions the normalisation's mean and variance are fitted with, at each step's centre:
    1, 3 annual harmonics, and 2 diurnal harmonics (UTC: each cell's own fit gives its local time) each modulated by
    1 and the first annual harmonic (the diurnal cycle of the heat flux is ~10 x larger in summer).
    """
    t = (torch.as_tensor(steps, dtype=torch.float64) + 0.5) * STEP_SECONDS / DAY_SECONDS    # days since 1970
    year = 2 * math.pi * t / 365.2425
    day = 2 * math.pi * t
    columns = [torch.ones_like(t)]
    for k in (1, 2, 3):
        columns += [torch.cos(k * year), torch.sin(k * year)]
    for k in (1, 2):
        for modulation in (torch.ones_like(t), torch.cos(year), torch.sin(year)):
            columns += [modulation * torch.cos(k * day), modulation * torch.sin(k * day)]
    return torch.stack(columns, dim=-1)


N_BASIS = 19


# =========================================================================================================
# Reading a year of the rerun
# =========================================================================================================

def u_to_t(field):
    """A u-cell field (..., H, W), NaN on land, averaged onto the t-cells: the mean of the defined corners among the
    four u-corners (i, j), (i-1, j), (i, j-1), (i-1, j-1), longitude periodic (as om2_grid.regrid_u_to_t)."""
    ne = field
    nw = np.roll(field, 1, axis=-1)
    south = lambda x: np.concatenate([np.full_like(x[..., :1, :], np.nan), x[..., :-1, :]], axis=-2)
    corners = np.stack([ne, nw, south(ne), south(nw)])
    count = np.isfinite(corners).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, np.nansum(corners, axis=0) / np.maximum(count, 1), np.nan).astype(field.dtype)


def _read(key, steps, where, opened):
    import netCDF4
    _, _, on_u = RERUN_NAMES[key]
    out = []
    runs = {}
    for k in steps:
        path, name, position = where[key][k]
        runs.setdefault((path, name), []).append(position)
    for (path, name), positions in runs.items():
        if path not in opened:
            opened[path] = netCDF4.Dataset(path)
            opened[path].set_auto_mask(False)
        var = opened[path][name]
        assert positions == list(range(positions[0], positions[-1] + 1))
        x = np.asarray(var[positions[0]:positions[-1] + 1])
        x = x.astype(np.float64 if x.dtype == np.float64 else np.float32)
        fill = getattr(var, "_FillValue", getattr(var, "missing_value", None))
        if fill is not None:
            x[x == x.dtype.type(fill)] = np.nan
        x[np.abs(x) > 1e19] = np.nan
        out.append(x)
    x = np.concatenate(out)
    return u_to_t(x) if on_u else x


# =========================================================================================================
# Worker pools: started fresh, and never left hanging
# =========================================================================================================
#
# Every pool of worker processes here is started with "spawn": each worker is a fresh Python, not a fork of the
# parent. A fork copies the parent's thread pools half-way through whatever they were doing; after the parent's own
# multi-threaded torch work, forked workers hung at 0 % CPU (the normalisation fit, December 2026) until the job's
# time limit. And every result is waited for with a time limit (map_watched): a pool that stops making progress
# raises an error, which ends the job, instead of idling until the wall-clock limit.

def worker_pool(n, initializer=None, initargs=()):
    import multiprocessing
    return multiprocessing.get_context("spawn").Pool(n, initializer, initargs)


def map_watched(pool, fn, jobs, timeout, label=""):
    """pool.map(fn, jobs), in order, but raising TimeoutError if any result takes longer than `timeout` seconds after
    the one before it (a hung pool); with `label`, prints each result's arrival."""
    import time
    pending = [pool.apply_async(fn, (job,)) for job in jobs]
    results, start = [], time.time()
    for k, result in enumerate(pending):
        results.append(result.get(timeout=timeout))
        if label:
            print(f"{label}: {k + 1}/{len(jobs)} done at {time.time() - start:.0f} s", flush=True)
    return results


_WORKER = {}


def _init_worker(where):
    _WORKER["where"], _WORKER["open"] = where, {}


def _read_job(job):
    key, steps = job
    return _read(key, steps, _WORKER["where"], _WORKER["open"])


class RerunYear:
    """
    Every rerun variable of one year, step by step, from the netCDF files in `folders` (the year's, and the next
    year's if it has come: the snapshot that ends 31 December may be stamped there). Records are found by their time
    stamps: a step value of step k is stamped at its centre, a snapshot at its end. LAST_RERUN_YEAR lacks its last
    day (n_steps is a day short).
    """

    def __init__(self, year, folders):
        import netCDF4
        self.year = year
        self.n_steps = ingested_steps(year)
        start = pd.Timestamp(year, 1, 1)
        self.where = {}
        for folder in folders:
            for path in sorted(p for pattern in STEP_FILES for p in Path(folder).rglob(pattern)):
                with netCDF4.Dataset(path) as ds:
                    if "time" not in ds.variables:
                        continue
                    t = ds["time"]
                    when = netCDF4.num2date(t[:], t.units, "proleptic_gregorian",
                                            only_use_cftime_datetimes=False, only_use_python_datetimes=True)
                    steps_in = np.array([(pd.Timestamp(w) - start).total_seconds() / STEP_SECONDS for w in when])
                    for key, (name, stamp, _) in RERUN_NAMES.items():
                        if name in ds.variables and "time" in ds[name].dimensions:
                            step = np.round(steps_in - stamp).astype(int)
                            # snapshots from k = -1: the state at the start of the year (the step before the first)
                            keep = (step >= (-1 if stamp == SNAPSHOT else 0)) & (step < self.n_steps)
                            for k, position in zip(step[keep], np.flatnonzero(keep)):
                                self.where.setdefault(key, {})[int(k)] = (str(path), name, int(position))
        for key, (_, stamp, _) in RERUN_NAMES.items():
            found = len(self.where.get(key, {}))
            if found != self.n_steps + (stamp == SNAPSHOT):
                raise ValueError(f"{year} {RERUN_NAMES[key][0]}: {found} of {self.n_steps + (stamp == SNAPSHOT)} steps found")
        self._open = {}

    def read(self, key, steps):
        """(len(steps), H, W) of `key` at the year's steps `steps` (consecutive), NaN on land, on the t-cells, in the
        file's own precision (temp_int_rhodz and salt_int_rhodz are float64: a step's change is below float32's)."""
        return _read(key, steps, self.where, self._open)

    def read_many(self, keys, steps, pool=None):
        """{key: read(key, steps)}, the keys decompressed in parallel by `pool` (each record is zlib-compressed on
        its own, and decompression is what an ingest spends its time on)."""
        if pool is None:
            return {key: self.read(key, steps) for key in keys}
        return dict(zip(keys, map_watched(pool, _read_job, [(key, list(steps)) for key in keys], timeout=900)))

    def close(self):
        for ds in self._open.values():
            ds.close()
        self._open = {}


def physical_steps(rerun, steps, ocean_cells, pool=None):
    """
    The state, the fluxes and the ice of consecutive steps of a RerunYear (step -1: the start of the year), at the
    ocean cells:
        state   (n, 6, N) float64  STATE at the end of each step (J/m2, psu kg/m2, degC, psu, m/s, m/s)
        fluxes  (n, 5, N) float64  FLUXES applied in each step: heat (the monthly data's total_surface_heat_flx),
                                   freshwater (pme_river), tau_x, tau_y, salt (1000 x the ice's and the restoring's)
        restoring (n, N)           the restoring's salt flux alone: the coupler recomputes it on the emulator's SSS
        aice (n, N)
    """
    keys = ["temp_int_rhodz", "salt_int_rhodz", "sst", "sss", "usurf", "vsurf"]
    if steps[0] >= 0:
        keys += HEAT_PARTS + ["pme_river", "sfc_salt_flux_coupler", "sfc_salt_flux_restore", "tau_x", "tau_y", "aice"]
    raw = rerun.read_many(keys, steps, pool)
    read = lambda key: raw[key].reshape(len(steps), -1)[:, ocean_cells].astype(np.float64)
    sst = read("sst")
    state = np.stack([CP0 * read("temp_int_rhodz"), read("salt_int_rhodz"),
                      sst - 273.15 if np.nanmean(sst) > 100.0 else sst, read("sss"), read("usurf"), read("vsurf")], axis=1)
    out = {"state": state}
    if steps[0] >= 0:
        restoring = 1000.0 * read("sfc_salt_flux_restore")
        out["fluxes"] = np.stack([sum(read(key) for key in HEAT_PARTS), read("pme_river"), read("tau_x"), read("tau_y"),
                                  1000.0 * read("sfc_salt_flux_coupler") + restoring], axis=1)
        out["restoring"] = restoring
        out["aice"] = np.clip(np.nan_to_num(read("aice")), 0.0, 1.0)
    for name in ("state", "fluxes"):
        if name in out and not np.isfinite(out[name]).all():
            raise ValueError(f"{rerun.year} {name}: {(~np.isfinite(out[name])).sum()} missing values at ocean cells")
    return out


# =========================================================================================================
# Ingest: one year -> one memory-mappable file
# =========================================================================================================

class Grid:
    """The shared grid: ocean cells (the monthly data's mask), cell areas, the weather cache and MOM's restoring
    target, loaded once."""

    def __init__(self, monthly_path, weather_path, restore_target_path):
        import xarray as xr
        monthly = xr.open_dataset(monthly_path)
        first = monthly["total_surface_heat_flx"].isel(time=0).values
        self.mask = np.isfinite(first)
        self.ocean_cells = np.flatnonzero(self.mask.ravel())
        area = monthly["area_t"].isel(time=0).values if "time" in monthly["area_t"].dims else monthly["area_t"].values
        self.area = (np.nan_to_num(area).astype(np.float64) * self.mask).ravel()[self.ocean_cells]
        self.latitude, self.longitude = monthly["yt_ocean"].values, monthly["xt_ocean"].values
        saved = torch.load(weather_path, weights_only=False, mmap=True)
        self.weather = saved["atmosphere"]                       # (M, 5, 248, N) float16, memory-mapped
        # MOM's monthly-mean top-cell rho_dzt from cycle 6 (the rerun reproduces it): the restoring's mass. Within a
        # month it varies by 0.12 % rms (the rerun's test output), and the coupler's rest makes the restoring on
        # ACCESS-OM2's own SSS exactly MOM's anyway.
        self.top_cell_mass = saved["top_cell_mass"]              # (M, N)
        self.month_starts = torch.tensor([year_start_step(int(m[:4])) + STEPS_PER_DAY *
                                          (pd.Timestamp(m + "-01") - pd.Timestamp(int(m[:4]), 1, 1)).days
                                          for m in saved["months"]])
        woa = xr.open_dataset(restore_target_path, decode_times=False)["salt"].values
        self.restore_target = np.nan_to_num(woa).reshape(12, -1)[:, self.ocean_cells].astype(np.float32)   # (12, N)

    def restoring_target(self, steps):
        """(len(steps), N): MOM's monthly target interpolated linearly between mid-months to each step's centre."""
        centre = np.datetime64(f"{FIRST_YEAR}-01-01T00:00", "s") + ((np.asarray(steps) + 0.5) * STEP_SECONDS).astype("timedelta64[s]")
        months = np.arange(np.datetime64(f"{FIRST_YEAR - 1}-12", "M"), np.datetime64("2020-01", "M"))
        starts = months.astype("datetime64[s]")
        middles = starts + ((months + 1).astype("datetime64[s]") - starts) / 2
        after = np.searchsorted(middles, centre, side="right")
        w = ((centre - middles[after - 1]) / (middles[after] - middles[after - 1])).astype(np.float32)[:, None]
        month_of_year = lambda k: (months[k].astype(int) % 12)
        return ((1 - w) * self.restore_target[month_of_year(after - 1)] + w * self.restore_target[month_of_year(after)]).astype(np.float32)


def native_open_ocean_fluxes(records, open_water, surface):
    """
    coupler.open_ocean_fluxes on one JRA55-do record per row, times the open-water fraction: (B, 4, cells) heat,
    freshwater, tau_x, tau_y into the ocean. records (B, 5, cells) float16 as the weather cache stores them;
    open_water (B, cells); surface (B, 3, cells) SST (K), u, v (m/s).
    """
    valid = torch.ones(records.shape[0], 1, device=surface.device)
    records_sum = _records_sum_compiled if surface.is_cuda else _records_sum
    sst, u_ocean, v_ocean = (surface[:, k, None] for k in range(3))
    with torch.autocast(device_type=surface.device.type, enabled=False):
        total = records_sum(records[:, :, None], valid, sst, u_ocean, v_ocean)
    return total * open_water[:, None]


def step_top_cell_mass(grid, steps):
    """(len(steps), N): the month's top-cell mass of each step."""
    month = torch.searchsorted(grid.month_starts, torch.as_tensor(steps).contiguous(), right=True) - 1
    return torch.as_tensor(grid.top_cell_mass)[month].float()


def step_records(weather, month_starts, steps):
    """(len(steps), 5, N) float16: the JRA55-do record applied in each step (jra_record), from the weather cache."""
    month, record = jra_record(torch.as_tensor(steps), month_starts)
    return torch.stack([weather[m, :, r] for m, r in zip(month.tolist(), record.tolist())])


@torch.no_grad()
def ingest_year(year, grid, out_dir=NATIVE_CACHE, device="cuda", chunk=16 * 8):
    """
    One rerun year -> out_dir/year_YYYY.pt (torch.save, memory-mappable), all at the ocean cells, physical units:
        state     (S, 6, N) float64  STATE at the end of every step (S = steps in the year, a day fewer in
                                     LAST_RERUN_YEAR); start (6, N): at its start
        coupled   (S, 5, N) float32  the fluxes MOM applied in every step: what the coupler gives on ACCESS-OM2's state
        rest      (S, 5, N) float32  coupled - B(ACCESS-OM2's state at the end of the step before) - R(its SSS then):
                                     the coupler adds B and R of the emulator's own state to it (NativeCoupler)
        aice      (S, N) float32
        daily     (days, 6, N) float64  the daily means of the state (the network's 60-day memory, NativeMemory)
        first_step               the year's first global step
    The state is float64: a column's step change is ~1e-6 of its content, below float32's resolution.
    Checks the budget: the ocean total of each column changes by exactly what its flux put in, every step.
    """
    folders = [RERUN / str(year)] + ([RERUN / str(year + 1)] if (RERUN / str(year + 1)).exists() else [])
    rerun = RerunYear(year, folders)
    workers = worker_pool(min(16, len(os.sched_getaffinity(0))), _init_worker, (rerun.where,))
    S, N = rerun.n_steps, len(grid.ocean_cells)
    first_step = year_start_step(year)
    out = {"state": torch.empty(S, 6, N, dtype=torch.float64), "coupled": torch.empty(S, 5, N), "rest": torch.empty(S, 5, N),
           "aice": torch.empty(S, N)}
    previous = torch.from_numpy(physical_steps(rerun, [-1], grid.ocean_cells, workers)["state"][0])
    out["start"] = previous.clone()
    area = torch.as_tensor(grid.area, device=device)
    budget = []
    for k0 in range(0, S, chunk):
        steps = list(range(k0, min(k0 + chunk, S)))
        x = {name: torch.from_numpy(value) for name, value in physical_steps(rerun, steps, grid.ocean_cells, workers).items()}
        before = torch.cat([previous[None], x["state"][:-1]])
        g = torch.as_tensor(steps) + first_step
        records = step_records(grid.weather, grid.month_starts, g).to(device)
        surface = before[:, SURFACE_FOR_COUPLER].to(device).float()
        bulk = native_open_ocean_fluxes(records, 1.0 - x["aice"].to(device).float(),
                                        torch.stack([surface[:, 0] + 273.15, surface[:, 1], surface[:, 2]], 1))
        ours = restoring_salt_flux(surface[:, 3], torch.from_numpy(grid.restoring_target(g.numpy())).to(device),
                                   step_top_cell_mass(grid, g).to(device), area)
        coupled = x["fluxes"].to(device)
        rest = coupled.clone()
        rest[:, :4] -= bulk.double()
        rest[:, 4] -= ours.double()
        sl = slice(steps[0], steps[-1] + 1)
        out["state"][sl], out["coupled"][sl], out["rest"][sl] = x["state"], x["fluxes"].float(), rest.float().cpu()
        out["aice"][sl] = x["aice"].float()
        weights = torch.from_numpy(grid.area)
        change = ((x["state"][:, :2] - before[:, :2]) * weights).sum(-1)
        put_in = STEP_SECONDS * (x["fluxes"][:, COLUMN_FLUXES] * weights).sum(-1)
        budget.append(torch.stack([change, put_in], -1))
        previous = x["state"][-1]
    rerun.close()
    workers.close()
    out["daily"] = out["state"].view(S // STEPS_PER_DAY, STEPS_PER_DAY, 6, N).mean(1)
    out["first_step"] = first_step
    b = torch.cat(budget)                                         # (S, 2 columns, change / put in)
    miss = ((b[..., 0] - b[..., 1]).pow(2).mean(0).sqrt() / b[..., 1].pow(2).mean(0).sqrt()).tolist()
    out["budget_miss"] = miss
    out_dir.mkdir(parents=True, exist_ok=True)
    # The compact copy training reads (native_pool.py), small enough for every training node's NVMe: the coupler's
    # per-step inputs and ACCESS-OM2's daily means (the loss's targets and the network's memory).
    # day_last2: the states at the end of each day's last two steps (a rollout started on the next day needs them).
    day_last2 = out["state"].view(S // STEPS_PER_DAY, STEPS_PER_DAY, 6, N)[:, -2:].reshape(S // STEPS_PER_DAY, 12, N)
    train = {"rest": out["rest"], "aice": out["aice"].half(), "daily": out["daily"].float(), "first_step": first_step,
             "day_last2": day_last2.float()}
    torch.save(train, str(out_dir / f"train_{year}.pt") + ".tmp")
    Path(str(out_dir / f"train_{year}.pt") + ".tmp").rename(out_dir / f"train_{year}.pt")
    torch.save(out, str(out_dir / f"year_{year}.pt") + ".tmp")
    Path(str(out_dir / f"year_{year}.pt") + ".tmp").rename(out_dir / f"year_{year}.pt")
    print(f"{year}: ingested {S} steps; budget rms(change - flux) / rms(flux): heat {miss[0]:.1e}, salt {miss[1]:.1e}",
          flush=True)
    return out


def restoring_salt_flux(sss, target, top_cell_mass, cell_area):
    """MOM's salinity restoring as the salt flux it is (psu kg/m2/s into the ocean): -S_REF x coupler.salinity_
    restoring (which gives it as the equivalent freshwater flux)."""
    return -S_REF * salinity_restoring(sss, target, top_cell_mass, cell_area)


# =========================================================================================================
# Normalisation: fitted on FIT_YEARS, then frozen
# =========================================================================================================

_FIT = {}


def _fit_year(job):
    """One year's least-squares sums (a worker of fit_normalisation): for the mean, the basis' Gram matrix and its
    products with the state and the fluxes; for the variance, its products with the squared anomalies from the mean
    fitted in the first pass (read from the file `means`; the workers are fresh processes, see worker_pool)."""
    year, cache, chunk, which, threads, means = job
    torch.set_num_threads(threads)
    if which != "mean" and _FIT.get("path") != means:
        _FIT.update(torch.load(means, weights_only=False), path=means)
    data = torch.load(cache / f"year_{year}.pt", weights_only=False, mmap=True)
    sums = None
    with torch.no_grad():
        for k0 in range(0, data["state"].shape[0], chunk):
            steps = torch.arange(k0, min(k0 + chunk, data["state"].shape[0]))
            b = basis(steps + data["first_step"])
            state, flux = data["state"][k0:k0 + len(steps)].double(), data["coupled"][k0:k0 + len(steps)].double()
            if which == "mean":
                parts = (b.T @ b, torch.einsum("sb,scn->bcn", b, state), torch.einsum("sb,scn->bcn", b, flux))
            else:
                state = state - torch.einsum("sb,bcn->scn", b, _FIT["state_mean"])
                flux = flux - torch.einsum("sb,bcn->scn", b, _FIT["flux_mean"])
                parts = (torch.einsum("sb,scn->bcn", b, state ** 2), torch.einsum("sb,scn->bcn", b, flux ** 2))
            sums = list(parts) if sums is None else [x + y for x, y in zip(sums, parts)]
    return sums


def fit_normalisation(grid, years=range(FIT_YEARS[0], FIT_YEARS[1] + 1), cache=NATIVE_CACHE, chunk=512):
    """
    Least-squares fits, per cell, of the mean and then the variance of the anomalies, on basis() (N_BASIS functions:
    the seasonal cycle, and the diurnal cycle modulated by the season), of the state and of the coupled fluxes, over
    `years`, on the CPU: one worker process per year reads and sums its year (reading /scratch is what takes the time:
    one process managed ~250 MB/s), and the sums are added. The first pass's means go to the workers by file. Saved to cache/normalisation.pt:
        state_mean, state_var   (N_BASIS, 6, N)  coefficients;  flux_mean (N_BASIS, 5, N)
        state_std_floor (6, N)  the std is never below it: the columns' std is constant (their annual rms), the
                                surface's floored at SURFACE_STD_FLOOR x its annual rms (as daily.py)
        flux_scale (5,)         one scale per flux: the area-weighted rms of its anomaly std
    """
    years = list(years)
    cpus = len(os.sched_getaffinity(0))
    workers = min(len(years), cpus)
    means = cache / "normalisation_first_pass.pt"
    jobs = lambda which: [(y, cache, chunk, which, max(1, cpus // workers), means) for y in years]
    add = lambda results: [sum(r[k] for r in results) for k in range(len(results[0]))]

    with worker_pool(workers) as pool:
        gram, rhs_state, rhs_flux = add(map_watched(pool, _fit_year, jobs("mean"), timeout=3600, label="normalisation, mean"))
    inverse = torch.linalg.inv(gram)
    state_mean = torch.einsum("ab,bcn->acn", inverse, rhs_state)
    flux_mean = torch.einsum("ab,bcn->acn", inverse, rhs_flux)

    torch.save({"state_mean": state_mean, "flux_mean": flux_mean}, means)
    with worker_pool(workers) as pool:
        rhs_state_var, rhs_flux_var = add(map_watched(pool, _fit_year, jobs("variance"), timeout=3600, label="normalisation, spread"))
    means.unlink()
    state_var = torch.einsum("ab,bcn->acn", inverse, rhs_state_var)
    flux_var = torch.einsum("ab,bcn->acn", inverse, rhs_flux_var)

    # Annual rms of the fitted std: the basis' constant term is the variance's mean over the year and the day.
    annual_state = state_var[0].clamp(min=0).sqrt()                                 # (6, N)
    floor = annual_state * SURFACE_STD_FLOOR
    floor[COLUMNS] = annual_state[COLUMNS]
    state_var[1:, COLUMNS] = 0.0                                                    # the columns: one std all year
    state_var[0, COLUMNS] = annual_state[COLUMNS] ** 2
    area = torch.as_tensor(grid.area)
    weight = area / area.sum()
    flux_scale = (flux_var[0].clamp(min=0) * weight).sum(-1).sqrt()                # (5,)
    saved = {"state_mean": state_mean.float(), "state_var": state_var.float(), "state_std_floor": floor.float(),
             "flux_mean": flux_mean.float(), "flux_scale": flux_scale.float(), "years": years}
    saved["tendency_std"] = fit_tendency_std(saved, grid, years, cache)
    torch.save(saved, cache / "normalisation.pt")
    return saved


def fit_tendency_std(saved, grid, years, cache=NATIVE_CACHE, blocks=8, length=128):
    """
    (6,) the ocean's (area-weighted) rms change of each variable's z-score in one 1.5-h step, over `blocks` stretches
    of `length` steps spread through each year: the size of the network's output (NativeStep). Without it the network
    has to learn changes of ~0.02 z (the columns, SST, SSS; u and v ~0.3) on an output whose natural size is 1, and
    its first updates make each step's change several times too big; 640 steps of that blew every 40-day rollout up.
    """
    norm = Normalisation(dict(saved, tendency_std=torch.ones(len(STATE))))
    weight = torch.as_tensor(grid.area, dtype=torch.float64)
    weight = weight / weight.sum()
    total, count = torch.zeros(len(STATE), dtype=torch.float64), 0
    for y in years:
        data = torch.load(cache / f"year_{y}.pt", weights_only=False, mmap=True)
        S = data["state"].shape[0]
        for k0 in torch.linspace(0, S - length - 1, blocks).long().tolist():
            steps = torch.arange(k0, k0 + length + 1) + data["first_step"]
            mean, std = norm.state(steps)
            z = (data["state"][k0:k0 + length + 1].double() - mean) / std
            total += ((z[1:] - z[:-1]) ** 2 * weight).sum(-1).sum(0)
            count += length
    return (total / count).sqrt().float()


class Normalisation(nn.Module):
    """
    The frozen normalisation on the GPU: mean and std of the state, mean of the coupled fluxes, at any steps, and the
    size of a step's change (tendency_std: the scale of the network's output, NativeStep). Always
    float64 and outside autocast: the heat content's mean is ~2e11 J/m2 (beyond float16), and the columns'
    climatological transport is the difference of two consecutive steps' means.
    """

    def __init__(self, saved):
        super().__init__()
        for name in ("state_mean", "state_var", "state_std_floor", "flux_mean", "flux_scale", "tendency_std"):
            self.register_buffer(name, saved[name].double().clone(), persistent=False)

    def state(self, steps):
        """(B, 6, N) float64 mean and std at global steps (B,)."""
        with torch.autocast(device_type=self.state_mean.device.type, enabled=False):
            b = basis(steps).to(self.state_mean.device)
            mean = torch.einsum("sb,bcn->scn", b, self.state_mean)
            std = torch.einsum("sb,bcn->scn", b, self.state_var).clamp(min=0).sqrt()
            return mean, torch.maximum(std, self.state_std_floor)

    def flux(self, steps):
        with torch.autocast(device_type=self.flux_mean.device.type, enabled=False):
            return torch.einsum("sb,bcn->scn", basis(steps).to(self.flux_mean.device), self.flux_mean)


# =========================================================================================================
# The coupler and the step
# =========================================================================================================

class NativeCoupler(nn.Module):
    """
    coupler(latest_z, inputs) -> (forcing_z, fluxes): every step, as ACCESS-OM2's coupling does,
        heat, freshwater, tau = rest(s) + B(the emulator's state at the end of s-1, JRA record of s) (1 - aice(s))
        salt                  = rest(s) + R(the emulator's SSS at the end of s-1)
    rest(s) is ACCESS-OM2's flux of step s minus B and R on ACCESS-OM2's own state at the end of s-1 (ingest_year),
    so on ACCESS-OM2's own state the coupled flux is exactly the flux MOM applied. B is the open-ocean bulk formulae
    (coupler.open_ocean_fluxes) on the step's JRA55-do record, R MOM's salinity restoring as a salt flux. The salt
    flux's other part, the ice's, is ACCESS-OM2's, prescribed with the ice.

        latest_z  (B, 6, H, W) the emulator's state (z-scores) at the end of step s-1
        inputs    the step's inputs ({"steps" (B,) global steps s, "records" (B, 5, N), "rest" (B, 5, N), "aice",
                  "top_cell_mass", "restoring_target" (B, N)}: StepData.inputs)
        forcing_z (B, 5, H, W) the network's forcing input;  fluxes (B, 5, N) FLUXES, physical, at the ocean cells
    """

    def __init__(self, grid, normalisation, device):
        super().__init__()
        self.normalisation = normalisation
        self.grid_shape = grid.mask.shape
        self.register_buffer("ocean_index", torch.from_numpy(grid.ocean_cells).long().to(device), persistent=False)
        self.register_buffer("cell_area", torch.from_numpy(grid.area).to(device), persistent=False)
        self.register_buffer("mask", torch.from_numpy(grid.mask.astype(np.float32)).to(device), persistent=False)

    def at_ocean(self, x):
        return x.flatten(2).index_select(-1, self.ocean_index)

    def to_grid(self, x):
        full = x.new_zeros(x.shape[0], x.shape[1], self.grid_shape[0] * self.grid_shape[1])
        return full.index_copy(-1, self.ocean_index, x).view(x.shape[0], x.shape[1], *self.grid_shape)

    def physical(self, z, steps):
        mean, std = self.normalisation.state(steps)
        return z * std + mean

    def forward(self, latest_z, inputs):
        steps = inputs["steps"]
        surface = self.physical(self.at_ocean(latest_z).double(), steps - 1)[:, SURFACE_FOR_COUPLER].float()
        bulk = native_open_ocean_fluxes(inputs["records"], 1.0 - inputs["aice"].float(),
                                        torch.stack([surface[:, 0] + 273.15, surface[:, 1], surface[:, 2]], 1))
        restoring = restoring_salt_flux(surface[:, 3], inputs["restoring_target"].float(), inputs["top_cell_mass"].float(),
                                        self.cell_area)
        fluxes = inputs["rest"].float() + torch.cat([bulk, restoring[:, None]], 1)
        forcing = (fluxes - self.normalisation.flux(steps)) / self.normalisation.flux_scale[None, :, None]
        return self.to_grid(forcing.float()), fluxes


MOUTH_FLUX = 1000.0      # W/m2: a fitted daily-mean heat flux beyond this, at any time of 1970-1980, is a river's runoff


def river_mouths(coupler):
    """(N,) bool: the cells where the fitted daily-mean heat flux (Normalisation.flux without its diurnal terms) passes MOUTH_FLUX at any time of
    FIRST_YEAR-1980 (open-ocean fluxes stay within a few hundred W/m2), and their ocean neighbours (the 8 around them:
    the runoff lands in a neighbouring cell some years). Longitude periodic."""
    steps = torch.arange(year_start_step(FIRST_YEAR), year_start_step(1981), 10 * STEPS_PER_DAY, device=coupler.mask.device)
    daily = basis(steps).to(coupler.normalisation.flux_mean)[:, :7]                 # the mean and 3 annual harmonics
    heat = torch.einsum("sb,bn->sn", daily, coupler.normalisation.flux_mean[:7, 0])
    near = coupler.to_grid((heat.abs().amax(0) > MOUTH_FLUX).float()[None, None])[0, 0]
    padded = torch.nn.functional.pad(near[None, None], (1, 1, 1, 1), mode="circular")[0, 0, :, :]
    padded[0], padded[-1] = 0, 0                                                     # no wrap north-south
    around = sum(padded[1 + di:padded.shape[0] - 1 + di, 1 + dj:padded.shape[1] - 1 + dj]
                 for di in (-1, 0, 1) for dj in (-1, 0, 1))
    return coupler.at_ocean((around > 0).float()[None, None])[0, 0] > 0


class NativeStep(nn.Module):
    """
    step(prior, forcing_z, steps, fluxes) -> (B, 6, H, W): the state (z-scores) at the end of step s.
    fluxes: (B, 2, N) the coupled heat and salt flux of the step (the coupler's fluxes[:, COLUMN_FLUXES]).

    The surface: the latest state plus the network's change, the network's output in units of a typical step's
    change of each variable (Normalisation.tendency_std). The columns, in flux form in physical units:
        X(s) = X(s-1) + 5400 F(s) + T - <T>,   T = T_clim + L x std
    F(s) the coupled heat or salt flux of the step, T the transport: its climatology T_clim (the change of the
    columns' fitted mean minus 5400 x the fitted mean flux: what balances the mean flux) plus the network's change L,
    with its ocean (area-weighted) mean removed, so the ocean totals change by exactly what the fluxes put in.
    At river mouths (river_mouths) T also carries away the flux's departure from its fitted mean, -5400 (F - F_mean),
    as the river plume does in ACCESS-OM2: there the runoff's heat moves between neighbouring cells from year to year
    (at the Amazon in 1981, 82 W/m2 in June where 1970-1980 fit 2,387), a change of ~36x the network's output scale
    per step, so left in the column it drained it out of range (|z| 500 by day 164). It is spread over the ocean with
    the rest of <T>, so the totals still change by exactly what the fluxes put in.

    prior (B, 4 x 6, H, W) the network's input state (NativeMemory.prior), forcing_z (B, 5, H, W), steps (B,).
    """

    def __init__(self, network, coupler):
        super().__init__()
        self.network = network                    # models.ForwardEmulator (+ noise channels for the CRPS ensemble)
        self.coupler = coupler
        self.n_prognostic = network.n_prognostic
        self.register_buffer("area_weight", (coupler.cell_area / coupler.cell_area.sum()).double(), persistent=False)
        self.register_buffer("mouth", river_mouths(coupler).double(), persistent=False)

    def forward(self, prior, forcing_z, steps, fluxes):
        c = self.coupler
        latest = prior[:, -self.n_prognostic:]
        # the network's output in units of a typical step's change (tendency_std), not of the state's whole std
        scale = c.normalisation.tendency_std.to(latest.dtype)[None, :, None, None]
        stepped = latest + scale * (self.network(prior, forcing_z, c.mask) - latest)
        change = c.at_ocean(stepped[:, COLUMNS] - latest[:, COLUMNS]).double()
        mean, std = (x[:, COLUMNS].double() for x in c.normalisation.state(steps))
        mean_before, std_before = (x[:, COLUMNS].double() for x in c.normalisation.state(steps - 1))
        flux_mean = c.normalisation.flux(steps)[:, COLUMN_FLUXES].double()
        transport = (mean - mean_before - STEP_SECONDS * flux_mean) + change * std
        transport = transport - STEP_SECONDS * (fluxes.double() - flux_mean) * self.mouth      # river mouths: carried away
        transport = transport - (transport * self.area_weight).sum(-1, keepdim=True)
        column = c.at_ocean(latest[:, COLUMNS]).double() * std_before + mean_before + STEP_SECONDS * fluxes.double() + transport
        out = stepped.clone()
        out[:, COLUMNS] = c.to_grid(((column - mean) / std).to(stepped.dtype))
        return out


# =========================================================================================================
# Memory: the last two steps and two 30-day means, as the monthly network's two months
# =========================================================================================================

MEMORY_BLOCK_DAYS = 30
MEMORY_DAYS = 2 * MEMORY_BLOCK_DAYS


class NativeMemory:
    """
    What the network sees of the past: the means of two 30-day blocks (the 60 whole days before the current one,
    oldest first) and the states at the end of the last two steps. Held as daily means: a 60-day ring (B, 60, 6, N)
    plus the current day's running sum, so a rollout keeps ~100 MB per row, not 960 steps. A day's mean is taken in
    physical units and normalised at midday, the same for ACCESS-OM2's days (StepData.true_memory) as for the
    emulator's. Every rollout starts at the start of a day and every row advances together, so a day ends for all
    rows at once.

        last2     (B, 12, H, W) z-scores at the end of steps s-2 and s-1
        ring      (B, 60, 6, N) daily-mean z-scores of the 60 days before the current day
        day_sum   (B, 6, N) physical sum of the current day's steps so far;  phase: steps of the day done (0..15)
    """

    def __init__(self, last2, ring, day_sum, phase):
        self.last2, self.ring, self.day_sum, self.phase = last2, ring, day_sum, phase

    def prior(self, to_grid):
        blocks = self.ring.unflatten(1, (2, MEMORY_BLOCK_DAYS)).mean(2)
        return torch.cat([to_grid(blocks[:, 0]), to_grid(blocks[:, 1]), self.last2], dim=1)

    def advance(self, new_z, steps, coupler):
        """The memory one step on: new_z (B, 6, H, W) the state at the end of global steps (B,). No gradient is kept
        in the ring."""
        last2 = torch.cat([self.last2[:, 6:], new_z.to(self.last2.dtype)], dim=1)
        day_sum = self.day_sum + coupler.physical(coupler.at_ocean(new_z.detach()).double(), steps)
        phase, ring = self.phase + 1, self.ring
        if phase == STEPS_PER_DAY:
            mean, std = coupler.normalisation.state(steps - STEPS_PER_DAY // 2)
            ring = torch.cat([ring[:, 1:], ((day_sum / STEPS_PER_DAY - mean) / std)[:, None].to(ring.dtype)], dim=1)
            day_sum, phase = torch.zeros_like(day_sum), 0
        return NativeMemory(last2, ring, day_sum, phase)

    def detach(self):
        return NativeMemory(self.last2.detach().clone(), self.ring, self.day_sum, self.phase)


# =========================================================================================================
# The data on disk, gathered per step
# =========================================================================================================

class StepData:
    """
    Every ingested year (memory-mapped: every process on a node shares one copy) and the grid's weather, gathered
    per step: true states (z-scores) and the coupler's inputs.
    """

    def __init__(self, years, grid, normalisation, cache=NATIVE_CACHE):
        self.years = {y: torch.load(cache / f"year_{y}.pt", weights_only=False, mmap=True) for y in years}
        self.grid, self.normalisation = grid, normalisation
        self._target_cache = {}

    def _where(self, steps):
        years = step_year(steps.numpy())
        return [(self.years[int(y)], int(s - self.years[int(y)]["first_step"])) for y, s in zip(years, steps.tolist())]

    def inputs(self, steps, device, pin=False):
        """The coupler's inputs of global steps (B,), on `device`."""
        where = self._where(steps)
        gathered = {name: torch.stack([data[name][k] for data, k in where]) for name in ("rest", "aice")}
        gathered["top_cell_mass"] = step_top_cell_mass(self.grid, steps)
        gathered["records"] = step_records(self.grid.weather, self.grid.month_starts, steps)
        gathered["restoring_target"] = torch.from_numpy(self.grid.restoring_target(steps.numpy()))
        out = {"steps": steps.to(device)}
        for name, value in gathered.items():
            out[name] = (value.pin_memory() if pin else value).to(device, non_blocking=pin)
        return out

    def truth(self, steps, device, pin=False):
        """(B, 6, N) physical states at the end of global steps (B,), on `device`."""
        x = torch.stack([data["state"][k] for data, k in self._where(steps)])
        return (x.pin_memory() if pin else x).to(device, non_blocking=pin)

    def true_memory(self, first_steps, device, to_grid, at_ocean):
        """NativeMemory of ACCESS-OM2 before each first step (B,), every one the first step of a day."""
        assert (first_steps % STEPS_PER_DAY == 0).all()
        ring = []
        for s in first_steps.tolist():
            days = s // STEPS_PER_DAY - MEMORY_DAYS + torch.arange(MEMORY_DAYS)
            rows = []
            for d in days.tolist():
                data, k = self._where(torch.tensor([d * STEPS_PER_DAY]))[0]
                rows.append(data["daily"][k // STEPS_PER_DAY])
            ring.append(torch.stack(rows))
        ring = torch.stack(ring).to(device)                                   # physical daily means
        # normalised at the same step as NativeMemory.advance: the day's last step - 8
        day_steps = (first_steps[:, None] // STEPS_PER_DAY - MEMORY_DAYS + torch.arange(MEMORY_DAYS)) * STEPS_PER_DAY + STEPS_PER_DAY // 2 - 1
        mean, std = self.normalisation.state(day_steps.flatten().to(device))
        ring = ((ring - mean.view(ring.shape)) / std.view(ring.shape)).float()
        last = torch.stack([first_steps - 2, first_steps - 1], 1).flatten()
        mean, std = self.normalisation.state(last.to(device))
        last2 = ((self.truth(last, device) - mean) / std).float().view(len(first_steps), 12, -1)
        return NativeMemory(to_grid(last2), ring, torch.zeros_like(ring[:, 0], dtype=torch.float64), 0)


class StepPrefetcher:
    """Gathers the inputs and the true states of the next steps on a background thread (pinned memory, a side
    stream), while the GPU works on the current ones. request(steps (B, n)) then get() -> list of n dicts."""

    def __init__(self, data, device):
        import concurrent.futures
        self.data, self.device = data, torch.device(device)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.pending = None

    def _gather(self, steps):
        pin = self.stream is not None
        def one(column):
            inputs = self.data.inputs(column, self.device, pin)
            inputs["truth"] = self.data.truth(column, self.device, pin)
            return inputs
        if self.stream is None:
            return [one(c) for c in steps.T], None
        with torch.cuda.stream(self.stream):
            out = [one(c) for c in steps.T]
            return out, self.stream.record_event()

    def request(self, steps):
        self.pending = self.pool.submit(self._gather, steps.cpu())

    def get(self):
        out, ready = self.pending.result()
        self.pending = None
        if ready is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(ready)
            for inputs in out:
                for value in inputs.values():
                    value.record_stream(current)
        return out


# =========================================================================================================
# Persistent rollouts: the long horizons for the cost of the scored steps alone
# =========================================================================================================
#
# The monthly training reached long horizons by running up to 48 months without gradients before the scored ones.
# At 1.5 h that would be ~23,000 steps before every few scored ones. Instead each GPU keeps its training rollouts
# going from one update to the next: an update scores the next few steps of every rollout and keeps their end
# (without gradients) as the next update's start. A rollout's age, the days since it last started from ACCESS-OM2,
# grows every update until it reaches its own limit (drawn between 0 and the current maximum age when it starts);
# then it starts again from ACCESS-OM2 at the start of a random training day. All rows advance together, so they
# keep one phase of the day (NativeMemory): a rollout due to start again waits for the end of the day.

STATE_LIMIT = 500.0  # |z| beyond which a rollout counts as blown up. ACCESS-OM2's own states reach |z| ~ 50-80 (SST at
                     # the sea-ice edge, where the std is small; the columns as they drift), so this catches only blow-ups

# The free runs' grid-scale dissipation (NativeDissipation): one Laplacian step of this strength on the surface z-scores
# after every step. From a sweep of 8 strengths (1981, the pilot's 1,200-update network, 8 members each, with the
# river-mouth transport): below 1.6e-4 the run left range in September; from 1.6e-4 to 1.3e-3 the error at month 12
# fell from 0.82 to 0.49 degC (SST) and 0.73 to 0.31 psu (SSS), little more beyond; at 1.3e-3 a day of it changes
# ACCESS-OM2's own daily SST by 6% and SSS by 9% of their true day-to-day change, energy above 2,000 km stays within
# 3% of ACCESS-OM2's, and the ensemble spread is ~2.7x smaller than at 1.6e-4. The columns are left alone: diffusing
# their z-scores would change their ocean totals. Training does not use it.
DISSIPATION = 1.3e-3
VECTORS = [4, 5]                                          # u, v: they change sign across the tripole fold
# The network's inputs that are grid components of vectors (its first layer flips them across the fold): u and v of
# each of the 4 prior states (NativeMemory.prior), then the wind stress among the forcings.
NETWORK_VECTOR_INPUTS = [6 * k + v for k in range(4) for v in VECTORS] + [24 + FLUXES.index("tau_x"), 24 + FLUXES.index("tau_y")]


class NativeDissipation(nn.Module):
    """
    forward(z) -> z + strength x L(z): one explicit diffusion step on (B, 6, H, W) z-scores, for the channels in
    `channels` (the rest returned unchanged).

    L exchanges between ocean neighbours only, so nothing crosses a coastline: east-west (longitude periodic),
    north-south, and across the tripole fold. Unlike constraints.GridScaleDissipation, which treats the fold as a wall,
    a cell (i) of the top row exchanges with its mirror (W - 1 - i), the neighbour MOM's fold condition gives it (on
    the 1 deg grid the pairs are <= 50 km apart, the row's own spacing 29-46 km); u and v change sign across the fold.
    The weights are symmetric, so the ocean sum of a scalar's z-scores is unchanged.
    """

    def __init__(self, mask, strength, channels=SURFACE, vectors=VECTORS):
        super().__init__()
        assert 0 <= strength < 0.1, "explicit diffusion over up to 5 neighbours is stable for strength < 0.1"
        self.strength = float(strength)
        ocean = (torch.as_tensor(mask) > 0).float()
        W = ocean.shape[-1]
        east = ocean * torch.roll(ocean, -1, -1)
        north = ocean * torch.roll(ocean, -1, -2)
        north[-1] = 0                                                            # the fold instead (below)
        self.register_buffer("mirror", torch.arange(W - 1, -1, -1), persistent=False)   # i -> W - 1 - i, top row
        self.register_buffer("fold", ocean[-1] * ocean[-1].flip(-1), persistent=False)
        self.register_buffer("east", east, persistent=False)
        self.register_buffer("north", north, persistent=False)
        self.register_buffer("ocean", ocean, persistent=False)
        sign = torch.ones(len(channels))
        sign[[channels.index(v) for v in vectors if v in channels]] = -1.0
        self.register_buffer("sign", sign[None, :, None], persistent=False)
        self.channels = list(channels)

    def forward(self, z):
        x = z[:, self.channels].float() * self.ocean
        flux_east = self.east * (torch.roll(x, -1, -1) - x)
        flux_north = self.north * (torch.roll(x, -1, -2) - x)
        change = flux_east - torch.roll(flux_east, 1, -1) + flux_north - torch.roll(flux_north, 1, -2)
        top = x[:, :, -1]
        change[:, :, -1] += self.fold * (self.sign * top[:, :, self.mirror] - top)
        out = z.clone()
        out[:, self.channels] = (x + self.strength * change).to(z.dtype)
        return out


class PersistentRollouts:
    """
    One GPU's training rollouts. n_rollouts x members rows (the members of a rollout share its steps).

        rollouts.memory                       where the next update starts (no gradients)
        rollouts.next_steps(n)                (rows, n) the global steps it predicts
        rollouts.carry_on(memory, n, max_age_steps, start_days)   keep its end; restart where due
    start_days: (D,) the global days (index of their first step / 16) a rollout may start on, with 60 days of memory
    and room for its steps before the training period ends.
    """

    def __init__(self, data, n_rollouts, members, device, to_grid, at_ocean, generator):
        self.data, self.n, self.members, self.device = data, n_rollouts, members, device
        self.to_grid, self.at_ocean, self.generator = to_grid, at_ocean, generator
        self.step = torch.zeros(n_rollouts, dtype=torch.long)     # the last step each rollout has reached
        self.age = torch.zeros(n_rollouts, dtype=torch.long)
        self.limit = torch.zeros(n_rollouts, dtype=torch.long)
        self.memory = None
        self.restarts = 0

    def start(self, start_days, max_age_steps):
        self._restart(torch.ones(self.n, dtype=torch.bool), start_days, max_age_steps)

    def _restart(self, which, start_days, max_age_steps):
        index = which.nonzero().flatten()
        if len(index) == 0:
            return
        days = start_days[torch.randint(len(start_days), (len(index),), generator=self.generator)]
        first = (days * STEPS_PER_DAY).repeat_interleave(self.members)
        fresh = self.data.true_memory(first, self.device, self.to_grid, self.at_ocean)
        if self.memory is None:
            self.memory = fresh
        else:
            rows = (index[:, None] * self.members + torch.arange(self.members)).flatten().to(self.device)
            self.memory.last2[rows] = fresh.last2.to(self.memory.last2.dtype)
            self.memory.ring[rows] = fresh.ring.to(self.memory.ring.dtype)
            self.memory.day_sum[rows] = 0.0
        self.step[index] = days * STEPS_PER_DAY - 1
        self.age[index] = 0
        self.limit[index] = torch.randint(max_age_steps + 1, (len(index),), generator=self.generator)
        self.restarts += len(index)

    def next_steps(self, n_steps):
        return (self.step[:, None] + 1 + torch.arange(n_steps)).repeat_interleave(self.members, dim=0)

    @torch.no_grad()
    def carry_on(self, memory, n_steps, max_age_steps, start_days, last_step, next_n):
        """Keep the end of an update. At the end of a day (all rows share its phase), start again every rollout past
        its age limit, about to pass last_step, or gone astray (non-finite, |z| > STATE_LIMIT); returns how many
        went astray."""
        self.memory = memory.detach()
        self.step += n_steps
        self.age += n_steps
        z = self.memory.last2.flatten(1).abs().amax(1).view(self.n, self.members).amax(1).cpu()
        astray = ~torch.isfinite(z) | (z > STATE_LIMIT)
        if self.memory.phase == 0:
            due = (self.age >= self.limit) | (self.step + next_n + STEPS_PER_DAY > last_step) | astray
            self._restart(due, start_days, max_age_steps)
        elif astray.any():
            # Cannot wait for the day's end: start those again now, and the day's phase restarts for every row.
            self._restart(torch.ones(self.n, dtype=torch.bool), start_days, max_age_steps)
            self.memory.phase = 0
        return int(astray.sum())


# =========================================================================================================
# Command line (jobs/native_pipeline.slurm)
# =========================================================================================================


def pending_years(rerun=RERUN, cache=NATIVE_CACHE):
    """Pulled years (rerun/YYYY/.pulled) not yet ingested, each once the next year has been pulled too: the state at
    the end of a year is the snapshot stamped 01:30 on 1 January of the next (LAST_RERUN_YEAR at once)."""
    pulled = {int(p.parent.name) for p in rerun.glob("*/.pulled")}
    return [y for y in sorted(pulled) if not (cache / f"year_{y}.pt").exists() and (y + 1 in pulled or y == LAST_RERUN_YEAR)]


if __name__ == "__main__":
    # python -m Experiment.native ingest   : ingest the earliest pending year, then fit the normalisation once FIT_YEARS are in
    import os
    import sys
    from .native_train import MONTHLY_PATH, RESTORE_TARGET_PATH, WEATHER_PATH
    grid = Grid(MONTHLY_PATH, WEATHER_PATH, RESTORE_TARGET_PATH)
    if sys.argv[1] == "fit":
        # python -m Experiment.native fit 1970 1980 : refit the normalisation on these (ingested) years, keeping the old
        # file. The normalisation should cover the training years: fitted on 1970-74 only, the columns' drift took
        # ACCESS-OM2's own z-scores past 50 by 1977.
        old = NATIVE_CACHE / "normalisation.pt"
        if old.exists():
            saved = torch.load(old, weights_only=False)
            old.rename(NATIVE_CACHE / f"normalisation_{saved['years'][0]}_{saved['years'][-1]}.pt")
        fit_normalisation(grid, years=range(int(sys.argv[2]), int(sys.argv[3]) + 1))
        print("normalisation fitted on", sys.argv[2], "-", sys.argv[3], flush=True)
        sys.exit(0)
    if sys.argv[1] == "tendency":
        # python -m Experiment.native tendency : add tendency_std to the current normalisation, on its own years
        saved = torch.load(NATIVE_CACHE / "normalisation.pt", weights_only=False)
        saved["tendency_std"] = fit_tendency_std(saved, grid, saved["years"])
        torch.save(saved, NATIVE_CACHE / "normalisation.pt")
        print("tendency_std", dict(zip(STATE, saved["tendency_std"].tolist())), flush=True)
        sys.exit(0)
    assert sys.argv[1:] == ["ingest"], "usage: python -m Experiment.native ingest | fit YEAR0 YEAR1 | tendency"
    # Up to SLURM_NTASKS years at once: each process takes the pending year of its own rank (on a GPU if it has one;
    # the pipeline runs on CPU nodes).
    rank = int(os.environ.get("SLURM_PROCID", 0))
    years = pending_years()
    if rank < len(years):
        device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", 0)))
            device = "cuda"
        torch.set_num_threads(4)
        ingest_year(years[rank], grid, device=device)
    if rank != 0:
        sys.exit(0)
    if torch.distributed.is_available() and int(os.environ.get("SLURM_NTASKS", 1)) > 1:
        # rank 0 waits for the others' years before fitting the normalisation: their files appear when they finish
        import time
        waited = 0
        while any(not (NATIVE_CACHE / f"year_{y}.pt").exists() for y in years[:int(os.environ["SLURM_NTASKS"])]) and waited < 7200:
            time.sleep(10)
            waited += 10
    fit = [NATIVE_CACHE / f"year_{y}.pt" for y in range(FIT_YEARS[0], FIT_YEARS[1] + 1)]
    if not (NATIVE_CACHE / "normalisation.pt").exists() and all(p.exists() for p in fit):
        fit_normalisation(grid)
        print("normalisation fitted on", FIT_YEARS, "and frozen", flush=True)
