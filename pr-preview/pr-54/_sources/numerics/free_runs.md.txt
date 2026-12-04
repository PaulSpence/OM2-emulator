# Free runs

A free run starts from ACCESS-OM2's state and steps on its own predictions for years, every step coupled. Two
things keep it bounded beyond what training gives.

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

Training does not use it.

## Exact budgets

See [global budgets](../physics/budgets.md): whatever the network does, the ocean totals follow the coupled fluxes.
