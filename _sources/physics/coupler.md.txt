# The coupler

The coupler computes the surface fluxes the emulated ocean receives (net heat, freshwater and wind stress)
**the way ACCESS-OM2 computes them**, from the JRA55-do atmosphere, the prescribed sea ice and the emulator's own
surface. It contains no neural network.

## Construction

Of everything the ocean receives, only part depends on the ocean surface: the open-ocean turbulent fluxes, the
upward longwave and the wind stress (through the SST and the surface current), and MOM's salinity restoring
(through the SSS). Downward radiation, rain, snow, runoff, the sea-ice terms and frazil do not. So for every step

$$
F \;=\; F_\text{OM2} \;-\; B(\text{OM2's surface}) \;+\; B(\text{emulator's surface}) \;+\; R(\text{emulator's SSS})
$$

where $F_\text{OM2}$ is ACCESS-OM2's own flux, $B$ the surface-dependent part and $R$ the salinity restoring. On
ACCESS-OM2's own surface the coupler returns ACCESS-OM2's flux; when the emulator's surface differs, the flux
responds exactly as ACCESS-OM2's formulae would.

$B(\text{OM2's surface})$ is taken at ACCESS-OM2's surface of the **predicted** step itself (not lagged), so the
remainder $F_\text{OM2} - B$ holds only what does not depend on the surface. Lagged, it would also hold ACCESS-OM2's
own surface change over the step being predicted, which the network learned to read off its forcing.

## The bulk formulae $B$

CICE's `gfdl_ocean_fluxes` → `surface_flux_1d` (`ncar_ocean_fluxes`, the Large–Yeager formulae), ported line by line
(`coupler.open_ocean_fluxes`):

- inputs: air temperature, specific humidity, wind, sea-level pressure (JRA55-do, remapped to the ocean grid with
  ACCESS-OM2's own weights), the SST and the surface current;
- the relative wind $\mathbf u_\text{ocean} - \mathbf u_\text{air}$ with a 1 m s⁻¹ gust;
- two iterations of the stability-dependent transfer coefficients;
- outputs, positive into the ocean: heat $-(Q_\text{sens} + L_v E + \sigma\,\text{SST}^4)$, freshwater $-E$,
  wind stress $-\rho_a c_d |\Delta\mathbf u|\,\Delta\mathbf u$;
- times the open-water fraction $1 - a_\text{ice}$.

They are evaluated on **every 3-hourly record** and averaged (monthly-mean weather gets the latent heat wrong by
~25 W m⁻², the formulae are that nonlinear). Offline check against MOM's daily output (2010): sensible, latent and
longwave heat and evaporation reproduced with R² = 1.0000.

## Salinity restoring $R$

MOM restores the SSS towards WOA13 (`salt_sfc_restore.nc`) as a salt flux over 21.28 days, under the ice too, with
its global mean removed (`zero_net_salt_restore`). As the freshwater flux it equals:

$$
R = \frac{\rho\,\Delta z_\text{top}\,(\text{SSS} - S_\text{target})}{\tau\,S_\text{ref}} - \langle\,\cdot\,\rangle,
\qquad \tau = 21.28\ \text{days},\ S_\text{ref} = 35
$$

with the target interpolated linearly in time between mid-months, as MOM does. Offline check (1958): R² = 0.999.

## Wind stress under the sea ice (daily step)

ACCESS-OM2's daily output has no wind stress, and CICE's stress on the ocean is saved only monthly. Over open water the
daily stress is $B$. Under the ice it is the stress ACCESS-OM2's ice put on ACCESS-OM2's ocean, **prescribed with
the ice**: CICE's drag law (`dragio = 0.00536`, no turning angle)

$$
\boldsymbol\tau_\text{ice→ocean} = -a_\text{ice}\,\rho_w\,c_{io}\,|\mathbf u_o - \mathbf u_i|\,(\mathbf u_o - \mathbf u_i)
$$

on ACCESS-OM2's **own** daily ocean and ice velocities and concentration. Its monthly means match CICE's monthly
stress with R² 0.973–0.997 (~10% rms).

Applied to the emulator's own current instead, the drag ran away: prescribed ice cannot be dragged along, so a current
that departs from ACCESS-OM2's meets a quadratically growing stress, once a day, and an early network answered it by
departing further (in the Kara Sea the stress reached 10⁵ forcing stds within five days). In ACCESS-OM2 the ice
responds and CICE recomputes the drag every coupling step; [run through payu](../running_with_payu.md) with CICE, the
emulator gets that feedback back.

## Gradients

The coupler is differentiable. In training, gradients flow from the fluxes back to the SST, current and SSS that made
them, so the network learns how its own surface changes the fluxes it will feel.

## The lag

To predict step $t+1$ the emulator needs the fluxes of $t+1$, which depend on the surface of $t+1$, which it has not
predicted yet. So $B$ uses its surface **anomaly** of step $t$ on the climatology of $t+1$: an explicit coupling
step. ACCESS-OM2 couples explicitly too, but its step is hours.

The cost, measured on ACCESS-OM2's own surface over 2005–2018:

| Step | Global-mean bias, heat | Global-mean bias, freshwater |
|---|---|---|
| month | −0.9 W m⁻² | −7 kg m⁻² yr⁻¹ |
| day | −0.62 W m⁻² | −5.6 kg m⁻² yr⁻¹ |
| no lag | 0 | 0 |

Over a step the real SST adjusts to that step's weather (a cold, windy month cools it, which limits its heat loss
and evaporation); the lagged SST has not. ~90% of the monthly bias comes from the SST, mostly September–February in
the tropics and subtropics. Iterating the coupling would remove most of it but would change ACCESS-OM2's coupling
sequence, so it is not done: the emulator must replace MOM in place.
