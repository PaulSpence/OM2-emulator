# What is emulated

ACCESS-OM2 couples three components through OASIS: the MOM5 ocean, the CICE5 sea ice and a data atmosphere
(YATM) that reads the JRA55-do reanalysis. ACCESS-OEm replaces **only the ocean**.

| Component | In ACCESS-OM2 | In ACCESS-OEm |
|---|---|---|
| Atmosphere | JRA55-do, 3-hourly, prescribed | the same JRA55-do records |
| Sea ice | CICE5, interactive | ACCESS-OM2's sea ice from the same run, **prescribed** (concentration; daily ice velocity for the daily step) |
| Air–sea fluxes | CICE's bulk formulae on the ocean's SST and current; MOM's salinity restoring | the same formulae on the **emulator's** SST, current and SSS ([the coupler](coupler.md)) |
| Ocean | MOM5, 1°, 50 levels | the emulator |

## The emulated state

ACCESS-OM2 at 1° (300 × 360 tripolar grid, 69,809 ocean cells), JRA55-do interannual forcing, cycle 6 of the OMIP2
spin-up, 1970–2018. Six fields, each a z-score (see [data](../numerics/data.md)):

| Variable | Units | What it is | Why it is in the state |
|---|---|---|---|
| `ocean_heat_content_2d` (OHC) | J m⁻² | full-depth column heat content, $\rho_0 c_p \int \theta\,dz$ | the quantity of interest |
| `ocean_freshwater_content_2d` | kg m⁻² | full-depth column freshwater content | its salt counterpart |
| `sst` | K | sea surface temperature | the coupler's heat flux and evaporation depend on it |
| `sss` | psu | sea surface salinity | MOM's salinity restoring depends on it |
| `u_surf`, `v_surf` | m s⁻¹ | top-level current, on the t-cells | the wind stress and turbulent fluxes use the wind relative to it |

The surface fields are not targets for their own sake: they are what the coupler needs to compute the fluxes the
way ACCESS-OM2 does, which gives the emulated ocean the **air–sea feedback**. A warm SST anomaly loses heat to the
air and decays; an emulator forced with ACCESS-OM2's own fluxes would never feel that, and nothing would stop it
drifting.

## Time stepping

Given the last two states and the forcing of the step being predicted, the network predicts the next state.
Chaining steps gives a free-running ocean. The monthly emulator steps a month; the daily emulator a day, which
shortens the lag between the surface and the fluxes it produces (see [the coupler](coupler.md#the-lag)).

## What it is not

- Not a reanalysis or a forecast system: it reproduces ACCESS-OM2, biases included.
- Not a sea-ice model: the ice does not respond to the emulated ocean.
- Not a full 3-D ocean: the interior appears only through the column contents.
