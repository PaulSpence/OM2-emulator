"""
Hard global budget constraint, shared by every paradigm.

After each model step the predicted content is shifted so the ocean-integrated
content change equals the surface flux integrated over that step. For the
column heat and freshwater content the global budget has no other term, so the
emulator can no longer drift globally, and the global trend follows the
forcing for any run length; the network only decides where the heat and
freshwater go.

The time step is the true month length. Between the centres of months a and b
the flux integral is F_a L_a / 2 + F_b L_b / 2 (L = month length): with a fixed
30-day month the 1970-2018 ACCESS-OM2 heat budget mis-closed by about half of
the OHC change, against about 5% with true month lengths.
"""

import torch
import torch.nn as nn


class GlobalBudgetConstraint(nn.Module):
    """
    forward(pred, previous, previous_index, target_index, flux_previous=None, flux_target=None)
        -> pred, with every enforced budget closed exactly.

    pred, previous   : (B, P, H, W) z-scores: the predicted next state and the
                       state it was predicted from
    previous_index,
    target_index     : (B,) time indices of those two states (their months)
    flux_previous,
    flux_target      : (B, C) ocean-integrated surface fluxes of those two months, one row per
                       sample, when the fluxes come from the coupler (each sample has
                       its own, computed from its own surface). Leave out to use ACCESS-OM2's
                       fluxes stored at construction (flux_global).

    For each budget, with content C = z * std + mean (physical, per cell):

        R = sum(area * (C_pred - C_previous)) - sign * (G_a L_a + G_b L_b) / 2

    where G is the ocean-integrated surface flux of a month. The correction
    adds k * std_target to C_pred with k = -R / sum(area * std_target): a
    uniform shift of the z-score over the ocean, so it is spread where the
    content varies and never divides by a small std. It is linear in pred, so
    gradients pass through it.
    """

    def __init__(self, budgets, content_std, mean_global, flux_global, month_seconds, area, mask):
        """
        budgets      : [(name, content_channel, flux_channel, flux_sign)]
        content_std  : {name: (T, H, W) std of the content, physical units}
        mean_global  : (T, P) ocean integral of the climatological mean of each prognostic variable
        flux_global  : (T, C) ocean integral of each forcing variable (physical)
        month_seconds: (T,) month lengths in seconds
        area, mask   : (H, W) cell area (m^2) and ocean mask
        """
        super().__init__()
        self.budgets = [(name, int(c), int(f), float(sign)) for name, c, f, sign in budgets]
        ocean_area = (area.double() * mask.double())
        # Non-persistent: rebuilt from the data, so they stay out of checkpoints.
        self.register_buffer("ocean_area", ocean_area, persistent=False)
        self.register_buffer("ocean", (mask > 0).float(), persistent=False)
        self.register_buffer("mean_global", mean_global.double(), persistent=False)
        self.register_buffer("flux_global", flux_global.double(), persistent=False)
        self.register_buffer("month_seconds", month_seconds.double(), persistent=False)
        for name, *_ in self.budgets:
            self.register_buffer(f"{name}_std", content_std[name].float(), persistent=False)

    def residual(self, pred, previous, previous_index, target_index, budget, flux_previous=None, flux_target=None):
        """(B,) budget residual R (content units x m^2) of one budget, and sum(area * std_target)."""
        name, c, f, sign = budget
        if flux_previous is None:   # ACCESS-OM2's fluxes of those months
            flux_previous = self.flux_global[previous_index]
            flux_target = self.flux_global[target_index]
        std = getattr(self, f"{name}_std")
        std_previous = std[previous_index].double()
        std_target = std[target_index].double()
        area = self.ocean_area
        change = ((pred[:, c].double() * std_target - previous[:, c].double() * std_previous) * area).sum(dim=(-2, -1))
        change = change + self.mean_global[target_index, c] - self.mean_global[previous_index, c]
        flux = sign * 0.5 * (flux_previous[:, f].double() * self.month_seconds[previous_index]
                             + flux_target[:, f].double() * self.month_seconds[target_index])
        return change - flux, (std_target * area).sum(dim=(-2, -1))

    def forward(self, pred, previous, previous_index, target_index, flux_previous=None, flux_target=None):
        out = pred.clone()
        for budget in self.budgets:
            residual, weight = self.residual(out, previous, previous_index, target_index, budget, flux_previous, flux_target)
            k = (residual / weight.clamp_min(1e-30)).to(pred.dtype)
            out[:, budget[1]] = out[:, budget[1]] - k[:, None, None] * self.ocean
        return out


def enforced_budgets(cfg):
    """{budget: ClosureConfig} enforced exactly: enforce=True, content predicted, flux in the forcing."""
    d = cfg.data
    return {
        name: c for name, c in cfg.loss.closures.items()
        if c.enforce and c.content_variable in d.prognostic and c.flux_variable in d.forcing
    }


def build_constraint(cfg, data):
    """The GlobalBudgetConstraint for cfg's enforced budgets, or None if there are none."""
    budgets = enforced_budgets(cfg)
    if not budgets:
        return None
    d, f = cfg.data, data.fields
    spec, std = [], {}
    for name, closure in budgets.items():
        c = d.prognostic.index(closure.content_variable)
        spec.append((name, c, d.forcing.index(closure.flux_variable), closure.surface_flux_sign))
        std[name] = f["prognostic_std"][:, c].contiguous()
    return GlobalBudgetConstraint(spec, std, f["prognostic_mean_global"], f["forcing_global"],
                                  f["month_seconds"], f["area"], f["mask"])


class GridScaleDissipation(nn.Module):
    """
    forward(pred) -> pred + strength * L(pred): one explicit Laplacian diffusion step on the predicted state
    (z-scores), applied every month of a free-running rollout before the budget constraint.

    pred : (B, P, H, W) z-scores; mask : (H, W) ocean mask, 1 = ocean

    L is the 5-point Laplacian over ocean neighbours only: no flux through coastlines, longitude periodic,
    closed at the south and north edges (the tripole fold is treated as a wall). Land comes out 0.

    Why: the network passes grid-scale noise on almost unchanged (one-step gain 0.97-1.00 for white noise,
    0.47-0.9 for smooth noise), and in the coupled control that noise grows until the run leaves ACCESS-OM2's
    range within ~5 years. A Laplacian step of strength 0.02 kept the deterministic network's 50-year RYF
    control in range. The stochastic (CRPS) network's worst cells still ran away at 0.02 (largest |z| in year 50:
    87 for seed 43); at 0.04 they stay bounded (21-26 for seeds 42, 43, though above 20 from years 4-7), at a cost
    of ~5% of its interannual variability; 0.06 and 0.08 changed little more. At 0.04 the step
    changes ACCESS-OM2's own monthly states by 2-8% of their true monthly change at zonal wavenumbers < 90.
    It is the emulator's counterpart of the explicit dissipation and filters of dynamical models (Laplacian
    filter in CREDIT, Schreck et al. 2025; spectral filters in Chattopadhyay & Hassanzadeh 2023). The
    neighbour weights are symmetric, so the plain sum over the ocean of every channel is unchanged.
    """

    def __init__(self, mask, strength):
        super().__init__()
        assert 0 <= strength < 0.125, "explicit diffusion is stable for strength < 1/8 (4 neighbours)"
        self.strength = float(strength)
        ocean = (mask > 0).float()
        east = ocean * torch.roll(ocean, -1, -1)            # 1 where the cell and its east neighbour are ocean
        north = ocean * torch.roll(ocean, -1, -2)
        north[-1] = 0                                        # no neighbour above the top row
        self.register_buffer("ocean", ocean, persistent=False)
        self.register_buffer("east", east, persistent=False)
        self.register_buffer("north", north, persistent=False)

    def laplacian(self, z):
        flux_east = self.east * (torch.roll(z, -1, -1) - z)       # exchange with the east neighbour
        flux_north = self.north * (torch.roll(z, -1, -2) - z)     # exchange with the north neighbour
        return flux_east - torch.roll(flux_east, 1, -1) + flux_north - torch.roll(flux_north, 1, -2)

    def forward(self, pred):
        z = pred.float() * self.ocean
        return (z + self.strength * self.laplacian(z)).to(pred.dtype)
