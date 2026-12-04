# Free runs

A free run starts from ACCESS-OM2's state and steps on its own predictions for years, every step coupled. Two
things keep it bounded beyond what training gives. (At the native step, two fixes in the step and the network itself
matter as much: the river-mouth transport, see [global budgets](../physics/budgets.md), and the sign flip of vectors
across the tripole fold, see [the network](network.md).)

## Grid-scale dissipation

The network passes grid-scale noise on almost unchanged (one-step gain 0.97–1.00 for white noise). Coupled, that
noise grew until the control left ACCESS-OM2's range within ~5 years. So every free-run step gets one explicit
Laplacian diffusion step (`GridScaleDissipation`):

$$
z \leftarrow z + \kappa\,\nabla^2_\text{ocean} z
$$

over ocean neighbours only (nothing crosses a coastline; longitude periodic; the edges are walls), which leaves the
ocean sum of every z-score unchanged. It is the emulator's counterpart of the explicit viscosity and filters of
dynamical models.

- Monthly: $\kappa = 0.04$ per month, applied before the budget constraint. At 0.04 the CRPS network's worst cells
  stay bounded over 50 years; the step changes ACCESS-OM2's own monthly states by 2–8% of their true monthly change at
  zonal wavenumbers below 90.
- Daily: $\kappa = 0.0013$ per day on the surface only (the monthly value spread over ~30 steps; not yet tuned).
  The columns are left alone: diffusing their z-scores would change their ocean totals.
- Native (1.5-h step): $\kappa = 1.3\times10^{-3}$ per step on the surface only (`native.DISSIPATION`), across the
  tripole fold too (`NativeDissipation`: a top-row cell exchanges with its mirror, u and v change sign). Chosen from
  a sweep of 8 strengths over 1981: below $1.6\times10^{-4}$ the run left range within the year; at
  $1.3\times10^{-3}$ the error at month 12 is ~40-60% lower than at $1.6\times10^{-4}$, a day of it changes
  ACCESS-OM2's own daily SST by 6% and SSS by 9% of their true change, the large scales are untouched (within 3%
  above 2,000 km), and the ensemble spread is ~2.7x smaller than at $1.6\times10^{-4}$.

Training does not use it.

## Exact budgets

See [global budgets](../physics/budgets.md): whatever the network does, the ocean totals follow the coupled fluxes.

## When a run goes astray

A member goes astray when any state z-score is non-finite or passes 500 (`native.STATE_LIMIT`). Native free runs
(`native_freerun`) record enough to see why without running again:

- every member: each day's largest |z| per variable and its cell (`peak`, `peak_cell`);
- a member that goes astray: `astray_member_MMM.pt`, its 60 daily-mean states up to that day and a restart state
  30–60 days before it, so only those days need running again for step-by-step detail.

That is how the first native free runs' "blow-up" in June turned out to be one heat column at the Amazon mouth
draining steadily from day 9, not the surface.

