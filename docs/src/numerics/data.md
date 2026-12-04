# Data and normalisation

## Sources

- **Monthly** (`1deg_ocean_heat_emulator_data_v5.nc`, built by `Extract_om2_data.ipynb`): ACCESS-OM2 1° IAF
  cycle 6, 1958–2018 (the emulators use 1970–2018). Column heat and freshwater content, SST, SSS, the top-level
  current averaged onto the t-cells, the net heat and freshwater fluxes and the wind stress.
- **Daily** (`cycle6_daily/`, one file per year, 1970–2018): SST, SSS, the surface current, the heat-flux parts and
  `pme_river` from MOM; sea-ice concentration, velocity and thermodynamic volume tendency from CICE. The column
  contents have no daily data (no ACCESS-OM2 run saves sub-monthly 3-D temperature and salinity); the daily
  emulator interpolates the monthly means between mid-months for its starting states and scores its columns only
  through their monthly means.
- **Coupler inputs**: JRA55-do v1.4 3-hourly air temperature, humidity, wind and pressure, remapped to the ocean
  grid with ACCESS-OM2's weights, stored in half precision for every month (~170 MB a month, 102 GB in all);
  MOM's salinity restoring target (WOA13) and top-cell mass.

## z-scores

Every state variable is stored as $z = (x - \bar x)/s$ for its cell and time of year, so $z = 0$ is the climatology
and $|z| = 1$ a typical anomaly there. The climatology is fitted over 1970–2000.

| | Monthly emulator | Daily emulator |
|---|---|---|
| mean $\bar x$ | per calendar month | 3 annual harmonics, tabulated on 366 days (1 March is always entry 60) |
| state std $s$ | per calendar month | **columns**: one per cell for the whole year (rms of the seasonal fit); **surface**: 3 harmonics fitted to the variance, never below 0.5 × the cell's annual rms |
| forcing scale | one number per flux for the whole ocean | the same |

The daily floors exist because the fitted variance collapses under the sea ice for part of the year: about 2,060
cells' column-heat std fell below 5% of its own maximum, and ~17,000 cells' SST std hit the fit's floor. ACCESS-OM2's
own anomalies there were up to 310 stds (99.99th percentile 18.5); with the floors, 63 (7.5).

The forcing uses **one scale per flux** because some cells' fluxes barely vary (under sea ice): dividing by their own
tiny std turned small coupler errors into z-scores of ~170.

Land is 0. The monthly record is held in memory as `(time, variable, lat, lon)`; the daily record (~17,900 days)
only at the 69,809 ocean cells, memory-mapped from its cache.
