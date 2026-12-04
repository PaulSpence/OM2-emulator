# Examples

Each notebook is a worked example: it explains every step in prose, shows every line of code it runs, and ends with
its tests. Cells headed `IDENTICAL CODE EXISTS IN src/...` are verbatim copies of the tested package code, placed
where they are first used; the test suite checks the package, the notebooks show it.

## Monthly emulator, deterministic

`notebooks/Ocean_Emulator_UNet.ipynb`. Next month = this month + UNet(last two months, next month's coupled
forcing). Trained with MSE + 2 × spectral loss on rollouts that lengthen from 1 to 4 to 12 months, then on
pushforward rollouts. Every prediction passes through the [global budget constraint](physics/budgets.md).

## Monthly emulator, CRPS ensemble

`notebooks/Ocean_Emulator_UNet_CRPS.ipynb`. Stage 1 as above; stage 2 adds four noise input channels (their
weights start at zero, so the ensemble starts out deterministic) and trains 4-member rollouts with the fair CRPS
plus the spectral loss, with input noise, scoring months 1–12, then 25–36, then 49–60 of free runs.

## Daily emulator

`notebooks/Ocean_Emulator_Daily.ipynb`. The same network and coupler physics with a one-day step:
SST, SSS and the current are predicted and scored daily; the column contents are carried in
[flux form](numerics/daily_step.md) and scored only through their monthly means. Training starts from persistence
with rollouts of 1, 5 and 15 days, then whole months; stage 2 is the CRPS ensemble after 0, 90 and 365 free days.

## Data extraction

`notebooks/Extract_om2_data.ipynb` (Gadi, CPU) builds the monthly dataset from ACCESS-OM2's output:
column contents from 3-D temperature and salinity, SST, SSS, the surface current and the surface fluxes on the
t-cells. `jobs/extract_dataset.pbs` runs it headless.
