# ACCESS-OEm

**ACCESS-OEm** (ACCESS Ocean Emulator) is a machine-learned replacement for the ocean model of
[ACCESS-OM2](https://github.com/COSIMA/access-om2), the 1° global ocean–sea ice model forced by the JRA55-do
atmosphere. It is meant to be swapped in **in place of the ocean model (MOM5)**: the prescribed atmosphere and the
coupler stay exactly as they are, and the emulated ocean feels the surface fluxes its own surface produces.

The goal is an ocean that runs for decades without drifting and with plausible variability, at a tiny fraction of
the cost of the dynamical model, so that large ensembles can separate forced from intrinsic variability.

```{admonition} The one rule
:class: important
The only neural network is the ocean. The atmosphere (JRA55-do, 3-hourly), the sea ice (prescribed from
ACCESS-OM2's run) and the air–sea fluxes (ACCESS-OM2's own bulk formulae, ported from CICE) are the real thing.
```

## Features

- **Two emulators**: a monthly step (`Ocean_Emulator_UNet`, `Ocean_Emulator_UNet_CRPS`) and a daily step
  (`Ocean_Emulator_Daily`).
- **State**: column heat and freshwater content, sea surface temperature and salinity, and the surface current, on
  ACCESS-OM2's 1° tripolar grid (300 × 360).
- **Physical coupler**: every flux is computed from the emulator's own SST, SSS and current with ACCESS-OM2's bulk
  formulae, salinity restoring and ice–ocean stress. Gradients flow through it in training.
- **Exact global budgets**: the ocean-total heat and freshwater change by exactly what the surface fluxes put in.
- **Deterministic and ensemble** networks: a UNet with partial convolutions and tripole-aware padding, trained
  with MSE or a fair CRPS plus a spectral loss.
- **Runs on** AMD MI250X (Setonix) and NVIDIA V100 and H200 (Gadi).

## Getting started

New here? Start with [why ocean emulation](why_ocean_emulation.md) and the [quick start](quick_start.md), then [running on HPC](running_on_hpc.md) for your machine. The
[physics](physics/overview.md) pages say what is emulated and what is not; the
[numerical implementation](numerics/data.md) pages say how.

```{toctree}
:hidden:
:caption: Home

why_ocean_emulation
quick_start
running_on_hpc
running_with_payu
examples
```

```{toctree}
:hidden:
:caption: Physics

physics/overview
physics/coupler
physics/budgets
```

```{toctree}
:hidden:
:caption: Numerical implementation

numerics/data
numerics/network
numerics/training
numerics/daily_step
numerics/free_runs
```

```{toctree}
:hidden:
:caption: Validation

validation
```

```{toctree}
:hidden:
:caption: Guides

simulation_tips
contributing
```

```{toctree}
:hidden:
:caption: Appendix

appendix/library
appendix/references
```
