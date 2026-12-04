# Global budgets

The ocean-total heat and freshwater content can change only through the surface. ACCESS-OEm enforces that exactly,
every step, so the emulated ocean can drift only if the coupled fluxes do.

## Monthly step: the budget constraint

Between months $a$ and $b$, with $C$ the content per m², $A$ the cell area, $F$ the ocean-total surface flux and $L$
the month length:

$$
\sum_\text{ocean} A\,(C_b - C_a) \;=\; \tfrac12\left(F_a L_a + F_b L_b\right)
$$

After every prediction `GlobalBudgetConstraint` computes the residual and removes it by shifting the predicted
z-score by the same amount at every ocean cell. In physical units the correction is proportional to each cell's
std, so it goes where the content normally varies. The network decides **where** heat and freshwater go; the
constraint fixes **how much** there is.

## Daily step: flux form

The daily emulator carries the two column contents in flux form instead (`daily.FluxFormStep`):

$$
X(d{+}1) = X(d) + 86400\,\tfrac12\big(F(d) + F(d{+}1)\big) + T - \langle T\rangle,
\qquad T = T_\text{clim} + L
$$

- $F$: the coupled heat (W m⁻²) or freshwater (kg m⁻² s⁻¹, restoring included) flux, averaged over the two days
  because the columns are daily means.
- $T_\text{clim}$: the climatological transport, the seasonal column change minus the seasonal coupled flux. It
  balances each cell's mean flux. Without it a column integrates its local mean flux: 100 W m⁻² for a year is
  3 × 10⁹ J m⁻², thousands of the column's stds.
- $L$: the network's output for the column, in units of the column's std: the transport anomaly.
- $\langle T\rangle$: the area-weighted ocean mean, removed so transport moves heat and freshwater around but never
  creates or destroys any.

The ocean total of each column then changes by exactly the ocean total of its flux (to ~10⁻⁷ in float64), and a
network that outputs nothing leaves each column anomaly changing only by its flux anomaly. ACCESS-OM2's own daily
heat budget closes this way to 3% rms.

## Native step: flux form, and river mouths

The native (1.5-h) emulator keeps the same flux form, step by step (`native.NativeStep`):

$$
X(s) = X(s{-}1) + 5400\,F(s) + T - \langle T\rangle,
\qquad T = T_\text{clim} + L\,\sigma
$$

with $F$ the coupled flux of the step, $T_\text{clim}$ the change of the column's fitted mean minus 5400 × the fitted
mean flux, and $L$ the network's output in units of a typical step's change.

**River mouths.** At the cells where the fitted daily-mean heat flux passes 1,000 W m⁻² (river runoff: the Amazon,
Congo, Orinoco and Ob/Yenisei, plus their neighbours; 29 cells, `native.river_mouths`), $T$ also carries away the
flux's departure from its fitted mean, $-5400\,(F - F_\text{mean})$, as the river plume does in ACCESS-OM2. The
runoff's heat lands in different cells from year to year: at the Amazon in June 1981 one cell got 82 W m⁻² where
1970–1980 fit 2,387. Left in the column, that departure is ~36 times the network's output scale per step, and it
drained the cell out of range by day 164 of every free run. The departure joins $\langle T\rangle$, so the ocean totals
still change by exactly what the fluxes put in. With it, no cell's 1981 budget asks the network for more than 2.5
output units per step.

## Why the heat flux includes frazil

The data's heat flux is `sfc_hflux_coupler + sfc_hflux_pme + sfc_hflux_from_runoff + frazil_3d_int_z`. With it,
the change of ACCESS-OM2's daily global heat content matches the flux to 3% rms (mean difference 0.003 W m⁻²);
the scalar diagnostic `total_net_sfc_heating` does not close and is not used.

## Why the freshwater flux includes the ice's salt flux

The data's freshwater flux is `pme_river` minus the ice's salt flux expressed as freshwater ($-1000 F_\text{salt}/35$).
ACCESS-OM2 saves no daily ice salt flux; CICE's is exactly $-\rho_i S_\text{ice} 10^{-3}\,\partial_t V_\text{thermo}$
with $S_\text{ice} = 5$ psu, which reproduces the monthly diagnostic with R² 0.99999.
