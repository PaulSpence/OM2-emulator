"""
The daily data for the daily-step emulator: ACCESS-OM2's daily ocean surface, surface fluxes and sea ice, and its
monthly column heat and freshwater content spread over the days, normalised once into one cache file.

Why daily: the monthly step lags the surface the bulk formulae see by a month, which costs -0.9 W/m2 and
-7 kg/m2/yr (see coupler.py, "Cost of the monthly step"). With a one-day step the lag is a day.

Source: 1deg_jra55_iaf_omip2_cycle6 (the run the monthly data comes from), 1970-2018, daily history, extracted on
Gadi into DAILY_DIR (make_cycle6_daily.py and the other make_*.py next to the data), one file per year:
    ocean_daily_YYYY.nc    sst (K), sss, usurf, vsurf (u-cells), sfc_hflux_coupler, sfc_hflux_pme,
                           sfc_hflux_from_runoff, frazil_3d_int_z (W/m2), pme_river (kg/m2/s)
    ice_daily_YYYY.nc      aice
    ice_vel_daily_YYYY.nc  uvel, vvel (CICE U-points = MOM u-cells)
    ice_dvidtt_daily_YYYY.nc  dvidtt (cm/day): CICE's thermodynamic ice volume tendency
The ocean files label their records 2 days earlier than the ice files; both hold one record per calendar day, so
records are matched by their position in the year.

What each daily field is:
    sst, sss               daily means (sst in K, as MOM writes it and as the monthly data holds it, whatever its
                           units attribute says)
    u_surf, v_surf         usurf, vsurf averaged from the four u-corners onto the t-cells (as the monthly data)
    heat flux              sfc_hflux_coupler + sfc_hflux_pme + sfc_hflux_from_runoff + frazil_3d_int_z: the monthly
                           data's total_surface_heat_flx (net_sfc_heating + frazil). Checked on 1990: the change of
                           ACCESS-OM2's daily global heat content (ocean_scalar_snapshot, end of day i+1 minus end of
                           day i) matches the ocean integral of day i+1's flux to 3 % rms, mean 0.003 W/m2.
    freshwater flux        pme_river (precipitation - evaporation + runoff + sea-ice melt water; it matches monthly
                           pme_net + runoff to 1e-12 kg/m2/s) - 1000 sfc_salt_flux_ice / S_REF, as the monthly data's
                           (om2_grid.surface_freshwater_flux). ACCESS-OM2 saves no daily sfc_salt_flux_ice; CICE's is
                           exactly -RHOI S_ICE 1e-3 dvidtt (dvidtt in m/s; ice made at the fixed ice salinity takes
                           its salt from the ocean): checked on Gadi against the monthly sfc_salt_flux_ice, R^2
                           0.99999 every year 1970-2018, rms difference 4e-10 against 1.6e-7 kg/m2/s (round-off).
    aice                   prescribed to the coupler (the open-water fraction)
    ice-ocean stress       the stress ACCESS-OM2's ice put on ACCESS-OM2's ocean, rebuilt with CICE's drag law from
                           their own daily velocities and concentration (ice_ocean_stress), averaged onto the t-cells:
                           prescribed with the ice (see "The daily coupler"). ACCESS-OM2 saves CICE's stress only
                           monthly (strocnx_m): the monthly means of the rebuild match it with R^2 0.973-0.997
                           (~10 % rms; ice_ocean_stress_check.txt, 1970-72).
    column heat and
    freshwater content     MONTHLY means only (no ACCESS-OM2 run saves sub-monthly 3D temperature and salinity):
                           linearly interpolated between mid-months to give every day a value. They serve as the
                           starting state of a rollout and as the climatology; training scores the daily emulator's
                           columns only through their monthly means, against the monthly data itself.

Normalisation: a smooth seasonal cycle per cell, fitted over the fit years: the mean is a sum of N_HARMONICS
annual harmonics, and so is the variance of the anomalies from it (a daily climatology from 31 years is too noisy
day by day). The column contents keep one std for the whole year (the rms of that fit), and the surface std is
floored at SURFACE_STD_FLOOR x its annual rms: both fall to nearly 0 under the sea ice for part of the year. Both
are tabulated on 366 days of the year (day_of_year: 29 Feb has its own entry, and in other years every day after
28 Feb skips it, so 1 March is always entry 60).

Everything is kept at the ocean cells only (69,809 of the 300 x 360 grid), which saves a third of the memory.
"""

import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as recompute_in_backward

from .coupler import _records_sum, _records_sum_compiled, salinity_restoring

DAILY_DIR = Path("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/cycle6_daily")
N_HARMONICS = 3
SURFACE_STD_FLOOR = 0.5   # the surface std is never below this fraction of the cell's annual rms std
RHOI = 917.0          # kg/m3, CICE5 ice_constants
S_ICE = 5.0           # psu, ACCESS-OM2's ice salinity (ice_constants; CICE's default is 4: the fit's slope is then 1.25)
S_REF = 35.0          # psu, the data's reference salinity (as coupler.S_REF)
DAY_SECONDS = 86400.0
STATE = ["ocean_heat_content_2d", "ocean_freshwater_content_2d", "sst", "sss", "u_surf", "v_surf"]
COLUMNS = STATE[:2]          # monthly only: interpolated to days
SURFACE = STATE[2:]          # daily
FLUXES = ["total_surface_heat_flx", "ocean_freshwater_flux"]
HEAT_PARTS = ["sfc_hflux_coupler", "sfc_hflux_pme", "sfc_hflux_from_runoff", "frazil_3d_int_z"]


# =========================================================================================================
# Small pieces
# =========================================================================================================

def ice_salt_flux(dvidtt):
    """CICE's salt flux into the ocean (kg/m2/s, MOM's sfc_salt_flux_ice) from its daily thermodynamic ice volume
    tendency dvidtt (cm/day): -RHOI S_ICE 1e-3 dvidtt. Ice growing at S_ICE takes its salt from the ocean."""
    return -RHOI * S_ICE * 1e-3 * np.nan_to_num(dvidtt) / (100.0 * DAY_SECONDS)


def u_to_t(field):
    """
    A u-cell field (..., H, W), NaN on land, averaged onto the t-cells: the mean of the defined corners among the
    four u-corners (i, j), (i-1, j), (i, j-1), (i-1, j-1), longitude periodic, the southern row from its two northern
    corners. numpy version of om2_grid.regrid_u_to_t (which the monthly data used).
    """
    ne = field
    nw = np.roll(field, 1, axis=-1)
    south = lambda x: np.concatenate([np.full_like(x[..., :1, :], np.nan), x[..., :-1, :]], axis=-2)
    corners = np.stack([ne, nw, south(ne), south(nw)])
    count = np.isfinite(corners).sum(0)
    total = np.nansum(corners, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(field.dtype)


def t_to_u(field):
    """
    A t-cell field (..., H, W) on the u-cells (each the north-east corner of its t-cell): the mean of the four t-cells
    around it, (i, j), (i+1, j), (i, j+1), (i+1, j+1), longitude periodic, the top row from its two t-cells. CICE's
    to_ugrid, for the ice concentration on its U-points (aiu).
    """
    east = np.roll(field, -1, axis=-1)
    north = lambda x: np.concatenate([x[..., 1:, :], np.full_like(x[..., :1, :], np.nan)], axis=-2)
    corners = np.stack([field, east, north(field), north(east)])
    count = np.isfinite(corners).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, np.nansum(corners, axis=0) / np.maximum(count, 1), np.nan).astype(field.dtype)


RHOW = 1026.0          # kg/m3, CICE5 ice_constants
DRAGIO = 0.00536       # cycle6 cice_in.nml (no turning angle: cosw = 1, sinw = 0)


def ice_ocean_stress(aice_u, ice_u, ice_v, ocean_u, ocean_v):
    """
    The stress (N/m2, x and y, into the ocean) CICE's ice puts on the ocean, on the U-points:
    -aiu rhow dragio |du| du, du = ocean - ice (CICE's strocn is the ocean's stress on the ice: minus this). Built here
    from ACCESS-OM2's OWN daily ocean and ice velocities, so it is prescribed with the ice: nothing in it depends on
    the emulator.
    """
    du, dv = ocean_u - ice_u, ocean_v - ice_v
    drag = -aice_u * RHOW * DRAGIO * np.sqrt(du * du + dv * dv)
    return (drag * du).astype(np.float32), (drag * dv).astype(np.float32)


def day_of_year(dates):
    """Entry 0..365 of the 366-day table for every date: 29 Feb is entry 59, 1 Mar always entry 60."""
    dates = pd.DatetimeIndex(dates)
    entry = dates.dayofyear.values - 1
    late_in_common_year = (~dates.is_leap_year) & (dates.month > 2)
    return entry + late_in_common_year


def harmonics(phase, n_harmonics=N_HARMONICS):
    """Design matrix (len(phase), 1 + 2 n): 1, cos(2 pi k phase), sin(2 pi k phase) for k = 1..n."""
    columns = [np.ones_like(phase)]
    for k in range(1, n_harmonics + 1):
        columns += [np.cos(2 * np.pi * k * phase), np.sin(2 * np.pi * k * phase)]
    return np.stack(columns, axis=1)


def seasonal_climatology(x, entries, n_harmonics=N_HARMONICS):
    """
    Smooth seasonal mean and std of every cell, on the 366 days of the year.

    x       : (T, N) values over the fit period
    entries : (T,) their day_of_year entries
    returns   mean, std: (366, N) float32. The mean is the least-squares fit of n_harmonics annual harmonics; the
              std is the root of the same fit to the squared anomalies (floored at 1 % of its own mean, so it is
              never 0 or negative).
    """
    table_phase = (np.arange(366) + 0.5) / 366
    design = harmonics(table_phase[entries], n_harmonics)              # (T, 1 + 2n)
    table = harmonics(table_phase, n_harmonics)                        # (366, 1 + 2n)
    solve = np.linalg.pinv(design)                                     # (1 + 2n, T)
    x = x.astype(np.float64)
    mean = table @ (solve @ x)                                         # (366, N)
    variance = table @ (solve @ (x - mean[entries]) ** 2)
    floor = (0.01 * variance.mean(0, keepdims=True)).clip(min=1e-30)
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, floor)).astype(np.float32)


def monthly_to_daily(monthly, month_starts, dates):
    """
    Monthly means (M, N) laid on days (T, N): linear in time between the middles of the months, held flat before
    the first middle and after the last.

    month_starts : (M,) first day of each month; dates : (T,) the days.
    """
    starts = pd.DatetimeIndex(month_starts)
    middle = (starts + (starts + pd.offsets.MonthBegin(1) - starts) / 2).values.astype("datetime64[s]").astype(np.float64)
    day = (pd.DatetimeIndex(dates) + pd.Timedelta(hours=12)).values.astype("datetime64[s]").astype(np.float64)
    upper = np.clip(np.searchsorted(middle, day), 1, len(middle) - 1)
    weight = np.clip((day - middle[upper - 1]) / (middle[upper] - middle[upper - 1]), 0.0, 1.0)[:, None]
    return ((1 - weight) * monthly[upper - 1] + weight * monthly[upper]).astype(np.float32)


# =========================================================================================================
# Reading
# =========================================================================================================

def read_daily_year(year, ocean_cells, folder=DAILY_DIR):
    """
    One year of daily fields at the ocean cells, each (days, N) float32:
        sst (degC), sss, u_surf, v_surf, total_surface_heat_flx (W/m2), ocean_freshwater_flux (kg/m2/s),
        aice (0..1), ice_tau_x, ice_tau_y (N/m2 into the ocean, averaged onto the t-cells)
    plus "dates" (days,) datetime64.
    """
    import netCDF4

    def read(path, names):
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_mask(False)
            out = {}
            for name in names:
                var = ds[name]
                x = var[:].astype(np.float32)
                fill = getattr(var, "_FillValue", getattr(var, "missing_value", None))
                if fill is not None:
                    x[x == np.float32(fill)] = np.nan
                x[np.abs(x) > 1e19] = np.nan
                out[name] = x
            return out

    ocean = read(folder / f"ocean_daily_{year}.nc", ["sst", "sss", "usurf", "vsurf", "pme_river"] + HEAT_PARTS)
    ice = read(folder / f"ice_daily_{year}.nc", ["aice"])
    velocity = read(folder / f"ice_vel_daily_{year}.nc", ["uvel", "vvel"])
    growth = read(folder / f"ice_dvidtt_daily_{year}.nc", ["dvidtt"])
    days = 366 if pd.Timestamp(year, 1, 1).is_leap_year else 365
    for name, x in {**ocean, **ice, **velocity, **growth}.items():
        if x.shape[0] != days:
            raise ValueError(f"{year} {name}: {x.shape[0]} daily records, expected {days}")

    at_ocean = lambda x: x.reshape(days, -1)[:, ocean_cells]
    aice = np.clip(np.nan_to_num(ice["aice"]), 0.0, 1.0)
    tau_x, tau_y = ice_ocean_stress(t_to_u(aice), velocity["uvel"], velocity["vvel"], ocean["usurf"], ocean["vsurf"])
    fields = {
        "sst": at_ocean(ocean["sst"]),
        "sss": at_ocean(ocean["sss"]),
        "u_surf": at_ocean(u_to_t(ocean["usurf"])),
        "v_surf": at_ocean(u_to_t(ocean["vsurf"])),
        "total_surface_heat_flx": at_ocean(sum(ocean[name] for name in HEAT_PARTS)),
        "ocean_freshwater_flux": at_ocean(ocean["pme_river"] - 1000.0 * ice_salt_flux(growth["dvidtt"]) / S_REF),
        "aice": at_ocean(aice),
        "ice_tau_x": at_ocean(np.nan_to_num(u_to_t(tau_x))),
        "ice_tau_y": at_ocean(np.nan_to_num(u_to_t(tau_y))),
    }
    for name in ("sst", "sss", "u_surf", "v_surf", "total_surface_heat_flx", "ocean_freshwater_flux"):
        bad = ~np.isfinite(fields[name])
        if bad.any():
            raise ValueError(f"{year} {name}: {bad.sum()} missing values at ocean cells")
    fields["dates"] = pd.date_range(f"{year}-01-01", periods=days, freq="D").values
    return fields


def _read_job(job):
    return read_daily_year(*job)


# =========================================================================================================
# The cache
# =========================================================================================================

def build_daily_fields(monthly_path, out_path, years=range(1970, 2019), fit_years=(1970, 2000), processes=12):
    """
    Read every year, normalise, and save the daily cache (torch.save; load it with torch.load(..., mmap=True)).

    monthly_path : the monthly data file (1deg_ocean_heat_emulator_data_v5.nc): the column contents, the ocean mask
                   (where its heat flux is defined) and the cell area, so both emulators share one grid
    Saved (T days, N ocean cells, 366 days of the year):
        state_z       (T, 6, N) float32  z-scores of STATE (columns: of the values interpolated from monthly means)
        state_mean,
        state_std     (366, 6, N)        the seasonal climatology, physical units
        fluxes        (T, 2, N) float32  ACCESS-OM2's daily heat (W/m2) and freshwater (kg/m2/s) flux
        flux_mean     (366, 2, N)        their seasonal mean
        flux_scale    (2,)               one scale per flux (as forcing_scale: area-weighted rms of the seasonal std)
        aice, ice_tau_x, ice_tau_y (T, N)  prescribed sea ice: concentration, its stress on the ocean (N/m2)
        column_monthly (M, 2, N) float32 ACCESS-OM2's monthly-mean column contents (the training targets)
        months        ["YYYY-MM"] (M);  day_month (T,) long: each day's month;  day_of_year (T,) long: table entry
        dates         ["YYYY-MM-DD"] (T); day_of_month (T,) long, 0-based
        ocean_index   (N,) long, position of each ocean cell in the flattened (300 x 360) grid
        mask, area    (300, 360)
        latitude, longitude, units
    """
    import xarray as xr

    monthly = xr.open_dataset(monthly_path)
    first = monthly["total_surface_heat_flx"].isel(time=0).values
    mask = np.isfinite(first)
    ocean_cells = np.flatnonzero(mask.ravel())
    area = np.nan_to_num(monthly["area_t"].isel(time=0).values if "time" in monthly["area_t"].dims
                         else monthly["area_t"].values).astype(np.float64) * mask

    years = list(years)
    with multiprocessing.get_context("fork").Pool(processes) as pool:
        per_year = pool.map(_read_job, [(year, ocean_cells) for year in years])
    joined = {name: np.concatenate([y[name] for y in per_year]) for name in per_year[0]}
    del per_year
    dates = pd.DatetimeIndex(joined.pop("dates"))
    entries = day_of_year(dates)

    # The monthly column contents, laid on the days.
    month_starts = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, 1) for t in monthly.indexes["time"]])
    keep = (month_starts >= pd.Timestamp(years[0], 1, 1)) & (month_starts <= pd.Timestamp(years[-1], 12, 1))
    month_starts = month_starts[keep]
    column_monthly = np.stack([monthly[v].values[keep].reshape(keep.sum(), -1)[:, ocean_cells] for v in COLUMNS], axis=1)
    for k, name in enumerate(COLUMNS):
        joined[name] = monthly_to_daily(column_monthly[:, k], month_starts, dates)

    day_month = np.searchsorted(month_starts.values, dates.values, side="right") - 1

    fit = (dates.year >= fit_years[0]) & (dates.year <= fit_years[1])
    state_mean, state_std, state_z = [], [], []
    for name in STATE:
        mean, std = seasonal_climatology(joined[name][fit], entries[fit])
        if name in COLUMNS:
            # One std for the whole year (the rms of the seasonal one): under the sea ice the fitted variance of the
            # column contents falls to its floor for part of the year (2,060 cells' heat content std below 5 % of its
            # own maximum), and z-scores there would be thousands.
            std = np.broadcast_to(np.sqrt((std.astype(np.float64) ** 2).mean(0, keepdims=True)), std.shape).astype(np.float32)
        else:
            # The surface keeps its seasonal std, but never below half its annual rms: in the sea-ice zone (~17,000
            # cells) the SST std falls to its floor under the ice, where ACCESS-OM2's own melt-season anomalies were
            # then 310 stds (99.99th percentile 18.5); with this floor 69 (7.5).
            annual = np.sqrt((std.astype(np.float64) ** 2).mean(0, keepdims=True))
            std = np.maximum(std, SURFACE_STD_FLOOR * annual).astype(np.float32)
        state_mean.append(mean)
        state_std.append(std)
        state_z.append(((joined.pop(name) - mean[entries]) / std[entries]).astype(np.float32))
    fluxes = np.stack([joined.pop(name) for name in FLUXES], axis=1)
    flux_mean, flux_scale = [], []
    weight = area.ravel()[ocean_cells] / area.ravel()[ocean_cells].sum()
    for k in range(len(FLUXES)):
        mean, std = seasonal_climatology(fluxes[fit, k], entries[fit])
        flux_mean.append(mean)
        flux_scale.append(float(np.sqrt(((std.astype(np.float64) ** 2) * weight).sum(1).mean())))

    units = {"ocean_heat_content_2d": "J/m2", "ocean_freshwater_content_2d": "kg m-2", "sst": "degC", "sss": "psu",
             "u_surf": "m/s", "v_surf": "m/s"}
    saved = {
        "state_z": torch.from_numpy(np.stack(state_z, axis=1)),
        "state_mean": torch.from_numpy(np.stack(state_mean, axis=1)),
        "state_std": torch.from_numpy(np.stack(state_std, axis=1)),
        "fluxes": torch.from_numpy(fluxes.astype(np.float32)),
        "flux_mean": torch.from_numpy(np.stack(flux_mean, axis=1)),
        "flux_scale": torch.tensor(flux_scale, dtype=torch.float32),
        "aice": torch.from_numpy(joined.pop("aice")),
        "ice_tau_x": torch.from_numpy(joined.pop("ice_tau_x")),
        "ice_tau_y": torch.from_numpy(joined.pop("ice_tau_y")),
        "column_monthly": torch.from_numpy(column_monthly.astype(np.float32)),
        "months": [t.strftime("%Y-%m") for t in month_starts],
        "day_month": torch.from_numpy(day_month),
        "day_of_year": torch.from_numpy(entries.astype(np.int64)),
        "day_of_month": torch.from_numpy((dates.day.values - 1).astype(np.int64)),
        "dates": [t.strftime("%Y-%m-%d") for t in dates],
        "ocean_index": torch.from_numpy(ocean_cells),
        "mask": torch.from_numpy(mask.astype(np.float32)),
        "area": torch.from_numpy(area),
        "latitude": monthly["yt_ocean"].values,
        "longitude": monthly["xt_ocean"].values,
        "units": [units[name] for name in STATE],
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, out_path)
    return saved


# =========================================================================================================
# The daily coupler
# =========================================================================================================
#
# The monthly coupler (coupler.py) with a one-day step. Per day d+1, from the emulator's surface of day d:
#     heat, freshwater = ACCESS-OM2's flux of d+1 - B(ACCESS-OM2's surface of d+1) + B(the emulator's surface)
#                        (+ R(the emulator's SSS) for the freshwater)
#     tau              = B(the emulator's surface) + ACCESS-OM2's ice-ocean stress of d+1
# B is the open-ocean bulk formulae (coupler.open_ocean_fluxes) averaged over the day's 8 three-hourly JRA55-do
# records, times the day's open-water fraction 1 - aice; R is MOM's salinity restoring (coupler.salinity_restoring)
# towards the WOA13 target interpolated to the day (MOM interpolates it linearly between mid-months).
#
# The wind stress needs no ACCESS-OM2 flux: the daily output has none, and it has the two parts that make it. Over
# open water it is B. Under the ice it is the stress ACCESS-OM2's ice put on ACCESS-OM2's ocean, prescribed with the
# ice (ice_tau_x, ice_tau_y: CICE's drag law on ACCESS-OM2's own daily currents, see ice_ocean_stress), as the monthly
# coupler takes ACCESS-OM2's whole stress and corrects only its open-water part.
#
# Why not CICE's drag law on the emulator's own current: with the ice velocity prescribed the drag cannot drag the
# ice along, so a current that departs from ACCESS-OM2's meets a quadratically growing stress, once a day, and the
# barely trained network answered it by departing further: in the Kara Sea the stress reached 1.5e5 forcing stds in
# five days (December 2026). In ACCESS-OM2 the ice responds and CICE recomputes the drag every coupling step; run
# through payu with CICE, the emulator gets that back.

RECORDS_PER_DAY = 8


def _day_records(weather, months, first_records):
    """(B, 5, 8, cells) float16: the day's records of every sample, gathered from the monthly weather (M, 5, 248,
    cells), which may be memory-mapped on the host."""
    return torch.stack([weather[m, :, r : r + RECORDS_PER_DAY] for m, r in zip(months.tolist(), first_records.tolist())])


def daily_open_ocean_fluxes(weather, months, first_records, open_water, surface):
    """
    The day-mean of coupler.open_ocean_fluxes over the day's 8 records, times the open-water fraction.

    weather       : (M, 5, MAX_RECORDS, cells) float16, as stored by coupler.read_coupler_inputs
    months        : (B,) each sample's month (position in weather); first_records : (B,) 8 x its day of the month
    open_water    : (B, cells);  surface : (B, 3, cells) SST (K), u, v (m/s)
    returns         (B, 4, cells) heat, freshwater, tau_x, tau_y into the ocean
    Unlike coupler.monthly_open_ocean_fluxes, no recompute of its own: training recomputes each whole day in the
    backward pass (daily_training_rollout), so only one day's bulk formulae are kept at a time. (A recompute nested
    in that one failed PyTorch's check that both passes save the same tensors once torch.compile recompiled.)
    """
    records = _day_records(weather, months, first_records).to(surface.device, non_blocking=True)
    valid = torch.ones(records.shape[0], RECORDS_PER_DAY, device=surface.device)
    records_sum = _records_sum_compiled if surface.is_cuda else _records_sum
    sst, u_ocean, v_ocean = (surface[:, k, None] for k in range(3))
    with torch.autocast(device_type=surface.device.type, enabled=False):
        total = records_sum(records, valid, sst, u_ocean, v_ocean)
    return total / RECORDS_PER_DAY * open_water[:, None]


class DailyCoupler(nn.Module):
    """
    coupler(latest_state, days) -> (forcing_z, fluxes)

        latest_state : (B, P, H, W) the emulator's state (z-scores) of day d
        days         : (B,) day index of d + 1, the day to compute the fluxes for
        forcing_z    : (B, 4, H, W) heat, freshwater, tau_x, tau_y as the network's forcing input (z-scores)
        fluxes       : (B, 4, cells) the same in physical units (W/m2, kg/m2/s, N/m2), at the ocean cells: the
                       column contents of the flux-form step take the heat and freshwater flux from here

    Its inputs (build_daily_coupler_inputs): the daily fields cache and the per-day coupler cache, both memory-mapped
    on the host (every process on a node shares one copy), and the monthly weather.
    """

    def __init__(self, fields, inputs, weather, surface_channels, device):
        super().__init__()
        self.surface_channels = list(surface_channels)
        self.grid_shape = tuple(fields["mask"].shape)
        ocean = fields["ocean_index"].long()
        buffers = {
            "ocean_index": ocean,
            "day_month": fields["day_month"].long(),
            "day_of_month": fields["day_of_month"].long(),
            "day_of_year": fields["day_of_year"].long(),
            "surface_mean": fields["state_mean"][:, self.surface_channels].float(),   # (366, 4, cells)
            "surface_std": fields["state_std"][:, self.surface_channels].float(),
            "forcing_mean": inputs["forcing_mean"].float(),                          # (366, 4, cells)
            "forcing_scale": inputs["forcing_scale"].float(),                        # (4,)
            "cell_area": fields["area"].flatten()[ocean].double(),
            "mask": fields["mask"].float(),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value.clone().to(device), persistent=False)
        # Per-day inputs, (T, ...) at the ocean cells: plain attributes, left where they are (memory-mapped host
        # memory); each step copies only its days to the GPU.
        self.per_day = {
            "rest": inputs["rest"],                     # (T, 2, cells) heat, freshwater: ACCESS-OM2's flux - B(its surface)
            "aice": fields["aice"], "ice_tau_x": fields["ice_tau_x"], "ice_tau_y": fields["ice_tau_y"],
            "top_cell_mass": inputs["top_cell_mass"],   # (T, cells)
            "restoring_target": inputs["restoring_target"],
        }
        self.weather = weather

    def _day(self, name, days):
        return self.per_day[name][days.cpu()].to(self.mask.device, non_blocking=True).float()

    def physical_surface(self, z_surface, days):
        """(B, 4, cells) SST (K), u, v (m/s), SSS (psu): surface z-scores laid on the climatology of `days`."""
        entry = self.day_of_year[days]
        return z_surface * self.surface_std[entry] + self.surface_mean[entry]

    def fluxes(self, latest_state, days):
        z_surface = latest_state[:, self.surface_channels].flatten(2).index_select(-1, self.ocean_index).float()
        surface = self.physical_surface(z_surface, days)
        aice = self._day("aice", days)
        bulk = daily_open_ocean_fluxes(self.weather, self.day_month[days], RECORDS_PER_DAY * self.day_of_month[days],
                                       1.0 - aice, surface[:, :3])
        restoring = salinity_restoring(surface[:, 3], self._day("restoring_target", days), self._day("top_cell_mass", days),
                                       self.cell_area)
        rest = self._day("rest", days)
        return torch.stack([rest[:, 0] + bulk[:, 0], rest[:, 1] + bulk[:, 1] + restoring,
                            bulk[:, 2] + self._day("ice_tau_x", days), bulk[:, 3] + self._day("ice_tau_y", days)], dim=1)

    def to_grid(self, x):
        """(B, C, cells) at the ocean cells -> (B, C, H, W), 0 on land."""
        full = x.new_zeros(x.shape[0], x.shape[1], self.grid_shape[0] * self.grid_shape[1])
        return full.index_copy(-1, self.ocean_index, x).view(x.shape[0], x.shape[1], *self.grid_shape)

    def forcing_z(self, fluxes, days):
        z = (fluxes - self.forcing_mean[self.day_of_year[days]]) / self.forcing_scale[None, :, None]
        full = z.new_zeros(z.shape[0], z.shape[1], self.grid_shape[0] * self.grid_shape[1])
        return full.index_copy(-1, self.ocean_index, z).view(z.shape[0], z.shape[1], *self.grid_shape)

    def forward(self, latest_state, days):
        fluxes = self.fluxes(latest_state, days)
        return self.forcing_z(fluxes, days), fluxes


@torch.no_grad()
def build_daily_coupler_inputs(fields, weather, woa, monthly_top_cell_mass, out_path, device, surface_channels,
                               fit_years=(1970, 2000), days_per_batch=64):
    """
    The daily coupler's per-day inputs, computed once on the GPU and saved (load with torch.load(..., mmap=True)).

    fields               : the daily fields cache (build_daily_fields)
    weather              : (M, 5, MAX_RECORDS, cells) the monthly weather cache (coupler_weather_all_v1.pt), same months
    woa                  : (12, cells) MOM's monthly salinity restoring target at the ocean cells (salt_sfc_restore.nc)
    monthly_top_cell_mass: (M, cells) MOM's monthly-mean top-cell rho_dzt (the monthly coupler cache)
    Saved:
        rest              (T, 2, cells) ACCESS-OM2's heat and freshwater flux minus B on ACCESS-OM2's own surface of
                          the same day (not lagged: no truth in the flux, as in the monthly coupler)
        top_cell_mass,
        restoring_target  (T, cells) the monthly values laid on the days (linear between mid-months, as MOM does
                          with the target)
        forcing_mean      (366, 4, cells) the seasonal mean of the coupled fluxes on ACCESS-OM2's surface: heat and
                          freshwater are ACCESS-OM2's own (+ the restoring on the climatological SSS, as the monthly
                          coupler adds), tau is B + ACCESS-OM2's ice-ocean stress
        forcing_scale     (4,) one scale per flux, as data.forcing_scale (area-weighted rms of the seasonal std)
    """
    dates = pd.DatetimeIndex(fields["dates"])
    month_starts = pd.DatetimeIndex([pd.Timestamp(m + "-01") for m in fields["months"]])
    month_of_year = np.array([t.month - 1 for t in month_starts])
    top_cell_mass = torch.from_numpy(monthly_to_daily(np.asarray(monthly_top_cell_mass, dtype=np.float32), month_starts, dates))
    restoring_target = torch.from_numpy(monthly_to_daily(np.asarray(woa, dtype=np.float32)[month_of_year], month_starts, dates))

    coupler_fields = dict(fields)
    T, cells = fields["aice"].shape
    inputs = {"rest": torch.zeros(T, 2, cells), "top_cell_mass": top_cell_mass, "restoring_target": restoring_target,
              "forcing_mean": torch.zeros(366, 4, cells), "forcing_scale": torch.ones(4)}
    coupler = DailyCoupler(coupler_fields, inputs, weather, surface_channels, device)
    fit = np.flatnonzero((dates.year >= fit_years[0]) & (dates.year <= fit_years[1]))
    fit_position = np.full(T, -1)
    fit_position[fit] = np.arange(len(fit))
    tau_fit = np.zeros((len(fit), 2, cells), dtype=np.float32)
    restoring_fit = np.zeros((len(fit), cells), dtype=np.float32)
    for first in range(0, T, days_per_batch):
        days = torch.arange(first, min(first + days_per_batch, T), device=device)
        truth = fields["state_z"][days.cpu()][:, surface_channels].to(device).float()          # (B, 4, cells)
        surface = coupler.physical_surface(truth, days)
        aice = coupler._day("aice", days)
        bulk = daily_open_ocean_fluxes(weather, coupler.day_month[days], RECORDS_PER_DAY * coupler.day_of_month[days],
                                       1.0 - aice, surface[:, :3])
        fluxes = fields["fluxes"][days.cpu()].to(device).float()
        inputs["rest"][days.cpu()] = (fluxes - bulk[:, :2]).cpu()
        where = fit_position[days.cpu().numpy()]
        if (where >= 0).any():
            keep = torch.from_numpy(where >= 0).to(device)
            tau = torch.stack([bulk[:, 2] + coupler._day("ice_tau_x", days), bulk[:, 3] + coupler._day("ice_tau_y", days)], 1)
            tau_fit[where[where >= 0]] = tau[keep].cpu().numpy()
            # The restoring on the climatological SSS of the day (z = 0): enters the freshwater forcing's mean.
            climatological = coupler.physical_surface(torch.zeros_like(truth), days)[:, 3]
            restoring_fit[where[where >= 0]] = salinity_restoring(climatological, coupler._day("restoring_target", days),
                                                                   coupler._day("top_cell_mass", days), coupler.cell_area)[keep].cpu().numpy()

    entries = fields["day_of_year"].numpy()[fit]
    area = fields["area"].flatten()[fields["ocean_index"]].numpy()
    weight = area / area.sum()
    restoring_mean, _ = seasonal_climatology(restoring_fit, entries)
    forcing_mean = [fields["flux_mean"][:, 0].numpy(), fields["flux_mean"][:, 1].numpy() + restoring_mean]
    forcing_scale = list(fields["flux_scale"].tolist())
    for k in range(2):
        mean, std = seasonal_climatology(tau_fit[:, k], entries)
        forcing_mean.append(mean)
        forcing_scale.append(float(np.sqrt(((std.astype(np.float64) ** 2) * weight).sum(1).mean())))
    inputs["forcing_mean"] = torch.from_numpy(np.stack(forcing_mean, axis=1).astype(np.float32))
    inputs["forcing_scale"] = torch.tensor(forcing_scale, dtype=torch.float32)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(inputs, out_path)
    return inputs


# =========================================================================================================
# The flux-form daily step
# =========================================================================================================

class FluxFormStep(nn.Module):
    """
    step(prior, forcing_z, mask, days, flux_previous, flux_next) -> (B, P, H, W) the state of `days` (z-scores)

    The surface channels as the monthly emulator: latest state + the network's change. The column heat and
    freshwater contents in flux form, in physical units:
        X(d+1) = X(d) + day x (F(d) + F(d+1)) / 2 + T - <T>,   T = T_clim + L
    F is the coupled heat (W/m2) or freshwater (kg/m2/s, restoring included) flux. T is the change by lateral and
    vertical transport: its climatology T_clim (the seasonal column change minus the seasonal flux, the transport
    that balances the mean flux) plus the network's output L for the column, in units of that column's seasonal std.
    <T> is its ocean (area-weighted) mean, taken out so transport moves heat and freshwater around but never makes or
    destroys any. The ocean total of each column then changes by exactly the ocean total of its flux, every day
    (ACCESS-OM2's own daily heat budget closes this way to 3 % rms: see build_daily_fields). The fluxes are averaged
    over the two days because the columns are daily means.

    Without T_clim a network that outputs nothing (the persistence start) would leave each column to integrate its
    local mean flux (100 W/m2 for a year is 3e9 J/m2, thousands of the column's stds): with it, the column anomaly
    changes only by the flux anomaly.

    prior          (B, n_prior P, H, W) z-scores, oldest first; forcing_z (B, C, H, W) the coupled forcing of `days`
    days           (B,) day index of the predicted day
    flux_previous,
    flux_next      (B, 2, cells) the coupled heat and freshwater flux of the latest day and of `days`
    flux_mean      (366, 2, cells) the seasonal mean of the coupled heat and freshwater flux (DailyCoupler's
                   forcing_mean[:, :2])
    """

    def __init__(self, network, fields, flux_mean, column_channels=(0, 1)):
        super().__init__()
        self.network = network                      # a models.ForwardEmulator (with noise channels for the CRPS ensemble)
        self.columns = list(column_channels)
        self.n_prognostic = network.n_prognostic
        ocean = fields["ocean_index"].long()
        area = fields["area"].flatten()[ocean].double()
        buffers = {
            "ocean_index": ocean,
            "area_weight": area / area.sum(),
            "day_of_year": fields["day_of_year"].long(),
            "state_mean": fields["state_mean"].float(),                           # (366, P, cells)
            "state_std": fields["state_std"].float(),
            "column_mean": fields["state_mean"][:, self.columns].double(),        # (366, 2, cells)
            "column_std": fields["state_std"][:, self.columns].double(),
            "flux_mean": torch.as_tensor(flux_mean).double(),                     # (366, 2, cells)
        }
        for name, value in buffers.items():
            self.register_buffer(name, value.clone(), persistent=False)

    def at_ocean(self, x):
        return x.flatten(2).index_select(-1, self.ocean_index)

    def physical(self, z, days):
        """(B, P, cells) z-scores at the ocean cells -> physical units of `days` (float64)."""
        entry = self.day_of_year[days]
        return z.double() * self.state_std[entry].double() + self.state_mean[entry].double()

    def column_physical(self, z_columns, days):
        """(B, 2, cells) z-scores of the columns at the ocean cells -> J/m2 and kg/m2 of `days` (float64)."""
        entry = self.day_of_year[days]
        return z_columns.double() * self.column_std[entry] + self.column_mean[entry]

    def forward(self, prior, forcing_z, mask, days, flux_previous, flux_next):
        latest = prior[:, -self.n_prognostic:]
        stepped = self.network(prior, forcing_z, mask)                       # latest + the network's change
        change = self.at_ocean(stepped[:, self.columns] - latest[:, self.columns]).double()
        entry, previous = self.day_of_year[days], self.day_of_year[days - 1]
        climatological = (self.column_mean[entry] - self.column_mean[previous]
                          - DAY_SECONDS * 0.5 * (self.flux_mean[previous] + self.flux_mean[entry]))
        transport = climatological + change * self.column_std[entry]
        transport = transport - (transport * self.area_weight).sum(-1, keepdim=True)
        flux = DAY_SECONDS * 0.5 * (flux_previous.double() + flux_next.double())
        column = self.column_physical(self.at_ocean(latest[:, self.columns]), days - 1) + flux + transport
        z = ((column - self.column_mean[entry]) / self.column_std[entry]).to(stepped.dtype)
        full = stepped.new_zeros(z.shape[0], z.shape[1], stepped.shape[-2] * stepped.shape[-1])
        full = full.index_copy(-1, self.ocean_index, z).view(z.shape[0], z.shape[1], *stepped.shape[-2:])
        out = stepped.clone()
        out[:, self.columns] = full
        return out


# =========================================================================================================
# Memory: two months, as the monthly emulator sees
# =========================================================================================================
#
# The monthly emulator sees the last two monthly means. The daily network sees the same two months, compactly: the
# means of the two 30-day blocks before the latest two days, then the latest two days themselves (4 states, not 62).
# The block means carry no gradient: training back-propagates through the scored days only.

MEMORY_BLOCK_DAYS = 30
MEMORY_DAYS = 2 * MEMORY_BLOCK_DAYS


def network_prior(state, history, to_grid):
    """
    The network's input state, (B, 4 P, H, W): the means of the two 30-day blocks before the latest two days (oldest
    first), then the latest two days.

    state    (B, 2 P, H, W) z-scores of days d-1 and d
    history  (B, MEMORY_DAYS, P, cells) z-scores of days d-61 .. d-2 at the ocean cells, oldest first
    to_grid  DailyCoupler.to_grid
    """
    blocks = history.unflatten(1, (2, MEMORY_BLOCK_DAYS)).mean(2)                      # (B, 2, P, cells)
    return torch.cat([to_grid(blocks[:, 0]), to_grid(blocks[:, 1]), state], dim=1)


def advance_history(history, state, at_ocean, n_prognostic):
    """The history one day on: drop its oldest day, add day d-1 (the older of state's two days), without gradients."""
    older = at_ocean(state[:, :n_prognostic]).detach().to(history.dtype)
    return torch.cat([history[:, 1:], older[:, None]], dim=1)


@torch.no_grad()
def daily_coupled_rollout(step, coupler, prior, history, first_day, n_days, dissipation, members=1, flux_previous=None):
    """
    Free-running daily rollout, every day's forcing from the coupler on the emulator's own previous day. Nothing per
    day is kept on the GPU or returned except small totals: a 49-year run has ~18,000 days.

    step       FluxFormStep;  coupler DailyCoupler
    dissipation GridScaleDissipation, one step per day on the SURFACE channels only: the columns stay exactly in
               flux form (a diffusion step on their z-scores would change their ocean totals)
    prior      (1 or members, 2 P, H, W) the states (z-scores) of days first_day - 2 and first_day - 1, and
    history    (1 or members, MEMORY_DAYS, P, cells) those of the MEMORY_DAYS days before them: ACCESS-OM2's, or the
               end of an earlier rollout (last_state, last_history)
    flux_previous (members, 4, cells) the coupled fluxes of day first_day - 1 (an earlier rollout's last_fluxes);
               None: computed from the prior's older day
    returns {
        "monthly": (members, months, P, cells) float32 on the CPU, the physical monthly mean of every predicted
                   calendar month (the first and last only over the days predicted in them), at the ocean cells,
        "months":  (months,) their month index,
        "column_totals": (members, n_days, 2) float64, ocean totals of the columns (J, kg) every day,
        "flux_totals":   (members, n_days, 4) float64, ocean totals of the coupled fluxes (W, kg/s, N, N) every day,
        "last_state", "last_history", "last_fluxes": to carry on from,
    }
    """
    device = next(step.parameters()).device
    was_training = step.training
    step.eval()
    P = step.n_prognostic
    state = prior.to(device).float()
    state = state.repeat(members // state.shape[0], 1, 1, 1)
    history = history.to(device).float()
    history = history.repeat(members // history.shape[0], 1, 1, 1)
    surface = torch.ones(P, dtype=torch.bool, device=device)
    surface[step.columns] = False
    days = torch.arange(first_day, first_day + n_days, device=device)
    months = coupler.day_month[days]
    month_list = torch.unique_consecutive(months)
    monthly = torch.zeros(members, len(month_list), P, len(coupler.ocean_index), dtype=torch.float64, device=device)
    count = torch.zeros(len(month_list), device=device, dtype=torch.float64)
    column_totals, flux_totals = [], []
    day = torch.full((members,), first_day - 1, device=device)
    if flux_previous is None:
        _, flux_previous = coupler(state[:, :P], day)
    flux_previous = flux_previous.to(device)
    position = 0
    for k in range(n_days):
        day = day + 1
        if k and months[k] != months[k - 1]:
            position += 1
        forcing, fluxes = coupler(state[:, -P:], day)
        pred = step(network_prior(state, history, coupler.to_grid), forcing, coupler.mask, day, flux_previous[:, :2], fluxes[:, :2])
        pred = torch.where(surface[:, None, None], dissipation(pred), pred)
        physical = step.physical(step.at_ocean(pred), day)                   # (members, P, cells)
        monthly[:, position] += physical
        count[position] += 1
        column_totals.append((physical[:, step.columns] * coupler.cell_area).sum(-1).cpu())
        flux_totals.append((fluxes.double() * coupler.cell_area).sum(-1).cpu())
        history = advance_history(history, state, step.at_ocean, P)
        state = torch.cat([state[:, P:], pred.to(state.dtype)], dim=1)
        flux_previous = fluxes
    step.train(was_training)
    return {"monthly": (monthly / count[None, :, None, None]).float().cpu(), "months": month_list.cpu(),
            "column_totals": torch.stack(column_totals, 1), "flux_totals": torch.stack(flux_totals, 1),
            "last_state": state, "last_history": history, "last_fluxes": flux_previous}


def daily_training_rollout(step, coupler, prior, history, first_days, free_days, scored_days, input_noise=0.0):
    """
    One training rollout of the flux-form step through the daily coupler: free_days without gradients (the
    pushforward), then scored_days with them. Every row of the batch has its own first day (the members of one
    sample's ensemble share theirs); all run the same number of days.

    prior       (B, 2 P, H, W) ACCESS-OM2's states (z-scores) of the two days before each row's first day, oldest first
    history     (B, MEMORY_DAYS, P, cells) ACCESS-OM2's states of the MEMORY_DAYS days before those, oldest first
    first_days  (B,) day index of each row's first predicted day
    input_noise std of the Gaussian noise (z-scores, ocean only) added every day to the state the network and the
                step see (as the monthly training); the coupler takes the state without it
    returns
        predictions (B, scored_days, P, H, W) z-scores of every scored day (the surface channels are scored daily)
        monthly     (B, S, 2, cells) float64, the monthly means of the column contents over the scored days, physical
                    units, one slot per calendar month the scored days touch (S = the most any row touches)
        months      (B, S) long, each slot's month index
        whole       (B, S) bool, True where the scored days cover the slot's whole month: only those are scored
                    (against ACCESS-OM2's monthly means, the only column data there is)
    Each scored step is computed again in the backward pass instead of kept (torch.utils.checkpoint, which replays the
    random numbers too): a month of daily steps would otherwise hold ~30 UNets' activations.
    """
    P = step.n_prognostic
    device = prior.device
    day = first_days.to(device) - 1
    state = prior

    def one_day(state, history, flux_previous, day):
        forcing, fluxes = coupler(state[:, -P:], day)
        seen = network_prior(state, history, coupler.to_grid)
        if input_noise:
            seen = seen + input_noise * torch.randn_like(seen) * coupler.mask
        return step(seen, forcing, coupler.mask, day, flux_previous[:, :2], fluxes[:, :2]), fluxes

    with torch.no_grad():
        _, flux_previous = coupler(state[:, :P], day)
        for _ in range(free_days):
            day = day + 1
            pred, flux_previous = one_day(state, history, flux_previous, day)
            history = advance_history(history, state, step.at_ocean, P)
            state = torch.cat([state[:, P:], pred.to(state.dtype)], dim=1)
    # Under mixed precision PyTorch caches 16-bit copies of the weights; copies made without gradients would cut the
    # scored days off from the weights.
    torch.clear_autocast_cache()

    # Calendar-month slots of every row's scored days, and which slots are whole months.
    scored = day[:, None] + 1 + torch.arange(scored_days, device=device)            # (B, scored_days)
    slot = coupler.day_month[scored] - coupler.day_month[scored[:, :1]]              # (B, scored_days), 0, 1, ...
    S = int(slot.max()) + 1
    months = coupler.day_month[scored[:, :1]] + torch.arange(S, device=device)       # (B, S)
    month_length = torch.bincount(coupler.day_month, minlength=int(coupler.day_month.max()) + 1)
    count = torch.zeros(scored.shape[0], S, device=device, dtype=torch.long).scatter_add_(1, slot, torch.ones_like(slot))
    whole = count == month_length[months.clamp(max=len(month_length) - 1)]
    sums = [0.0] * S
    predictions = []
    for k in range(scored_days):
        day = day + 1
        pred, flux_previous = recompute_in_backward(one_day, state, history, flux_previous, day, use_reentrant=False)
        predictions.append(pred)
        columns = step.column_physical(step.at_ocean(pred[:, step.columns]), day)    # (B, 2, cells)
        for s in range(S):
            sums[s] = sums[s] + columns * (slot[:, k] == s).double()[:, None, None]
        history = advance_history(history, state, step.at_ocean, P)
        state = torch.cat([state[:, P:], pred.to(state.dtype)], dim=1)
    monthly = torch.stack(sums, dim=1) / count.clamp(min=1).double()[:, :, None, None]
    return torch.stack(predictions, dim=1), monthly, months, whole
