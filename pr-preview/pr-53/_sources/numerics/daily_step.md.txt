# The daily step

`src/Experiment/daily.py`, `notebooks/Ocean_Emulator_Daily.ipynb`.

## Why

The monthly step lags the surface the bulk formulae see by a month (−0.9 W m⁻² and −7 kg m⁻² yr⁻¹ globally).
With a day the lag costs −0.62 W m⁻² and −5.6 kg m⁻² yr⁻¹: smaller, but only about a third smaller, because much of
the bias is the response within the day.

## One day

For day $d+1$, from the emulator's state of days $d-1$ and $d$:

1. **Coupler** (`DailyCoupler`): the day's 8 three-hourly JRA55-do records, the day's ice concentration and
   velocity, and the emulator's surface of day $d$ give the heat, freshwater and stress of day $d+1$, as in
   [the coupler](../physics/coupler.md), plus the ice–ocean stress.
2. **Network**: the UNet's change for all six variables.
3. **Surface**: latest + change.
4. **Columns**: [flux form](../physics/budgets.md#daily-step-flux-form), with the climatological transport and the
   network's transport anomaly.

## Scoring

The surface (SST, SSS, u, v) every day against ACCESS-OM2's daily means; the columns only through monthly means of
whole calendar months inside the scored days. Rollouts shorter than 28 days start on a random day of the sample's
month and score only the surface; month rollouts start on the 1st and score 31 days.

## Caches

`build_daily_fields` reads the 49 years in parallel and writes one normalised cache (`daily_fields_v4.pt`, 57 GB);
`build_daily_coupler_inputs` computes, on the GPU, every day's flux remainder ($F_\text{OM2} - B$ on ACCESS-OM2's
same-day surface), the restoring target and top-cell mass laid on the days, and the coupled forcing's seasonal mean
and scales (`daily_coupler_v3.pt`, 20 GB). Checks: the monthly means of the daily fluxes match the monthly data to
round-off (heat rms difference 7.5 × 10⁻⁶ W m⁻²).
