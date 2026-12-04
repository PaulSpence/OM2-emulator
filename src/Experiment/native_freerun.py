"""
Long free runs of the native (1.5-h) emulator, and ACCESS-OM2's own output reduced the same way: what the paper's
figures read (paper/).

An ensemble starts from ACCESS-OM2's state at the start of a year and runs freely, at the native step with the
coupler on its own state every step, for years. Member 0 starts from ACCESS-OM2's state exactly; every other member
from that state plus PERTURBATION x white noise (z-scores) in its last two steps: the ensemble's spread is then the
emulator's own (intrinsic) variability, its mean the forced response. After every step the surface gets one step of
grid-scale dissipation (native.NativeDissipation), as the daily and monthly free runs, but across the tripole fold too.

    srun ... python -m Experiment.native_freerun run NETWORK OUT FIRST_YEAR LAST_YEAR    (MEMBERS_PER_GPU on each GPU)
    python -m Experiment.native_freerun accessom2 OUT FIRST_YEAR LAST_YEAR                (CPU)

Each member (OUT/member_MMM.pt) and ACCESS-OM2 (OUT/accessom2.pt) is written as
    daily       (days, 8) float64  globals of every day: the ocean totals of the heat (J) and salt (psu kg) content;
                                   the area-weighted means of SST (degC), SSS (psu), u, v (m/s), the net heat flux into
                                   the ocean (W/m2) and the freshwater flux (kg/m2/s)
    monthly     (months, 8, N) float32  monthly means of the same 8 quantities at every ocean cell (N)
    first_day   the global day of daily[0];  months  the calendar months of monthly (numpy datetime64[M])
    astray_day  the first day the member went astray (non-finite or |z| > STATE_LIMIT), -1 if it never did
    peak        (days, 6) float32  the largest |z| of each variable at the end of every day;  peak_cell (days, 6) int32
                its ocean cell (index into the grid's ocean cells)

A member that goes astray also writes OUT/astray_member_MMM.pt, enough to look at the blow-up without running again:
    ring        (60, 6, N) the daily-mean states (z-scores) of the 60 days up to the day it went astray
    restart     the member's NativeMemory (last2, ring, day_sum, phase) at the start of restart_day, RESTART_DAYS to
                2 x RESTART_DAYS before it went astray: running on from it needs only those days
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import native as nat
from . import native_pool as pool

MEMBERS_PER_GPU = 8
RESTART_DAYS = 30                # a member's state is kept every RESTART_DAYS days, for its astray file
PERTURBATION = 1e-3              # z-score std of the starting perturbation (every member but member 0)
GLOBALS = ["heat_content_J", "salt_content_psu_kg", "sst_degC", "sss_psu", "u_m_s", "v_m_s",
           "net_heat_flux_W_m2", "freshwater_flux_kg_m2_s"]
TOTAL = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool)   # ocean totals; the rest area-weighted means


def day_month(days):
    """Calendar months (datetime64[M]) of global days."""
    start = np.datetime64(f"{nat.FIRST_YEAR}-01-01", "D")
    return (start + np.asarray(days)).astype("datetime64[M]")


def year_days(first_year, last_year):
    """Global days [first, last) from 1 January of first_year to the last ingested day of last_year."""
    first = nat.year_start_step(first_year) // nat.STEPS_PER_DAY
    last = (nat.year_start_step(last_year) + nat.ingested_steps(last_year)) // nat.STEPS_PER_DAY
    return first, last


class Reduction:
    """Daily globals and monthly-mean maps of (B, 8, N) physical daily means, month by month (maps to the host)."""

    def __init__(self, cell_area, B, n_days):
        self.cell_area = cell_area.double()
        self.weight = self.cell_area / self.cell_area.sum()
        self.total = TOTAL.to(cell_area.device)
        self.daily = torch.empty(B, n_days, 8, dtype=torch.float64)
        self.monthly, self.months = [], []
        self.month_sum, self.month_days, self.month = None, 0, None

    def add(self, i, day, x):
        """x (B, 8, N) physical daily means of global day `day`, the run's i-th day."""
        x = x.double()
        self.daily[:, i] = torch.where(self.total, (x * self.cell_area).sum(-1), (x * self.weight).sum(-1)).cpu()
        month = day_month(day)
        if self.month is not None and month != self.month:
            self._close()
        if self.month_sum is None:
            self.month, self.month_sum, self.month_days = month, torch.zeros_like(x), 0
        self.month_sum += x
        self.month_days += 1

    def _close(self):
        self.monthly.append((self.month_sum / self.month_days).float().cpu())
        self.months.append(self.month)
        self.month_sum, self.month_days, self.month = None, 0, None

    def finish(self):
        if self.month_sum is not None:
            self._close()
        return self.daily, torch.stack(self.monthly, 1), np.array(self.months)      # monthly (B, months, 8, N)


@torch.no_grad()
def run(network_path, out, first_year, last_year):
    rank, world, device = pool.setup()
    torch.manual_seed(4242 + rank)
    grid, normalisation, coupler, step, _, _, _ = pool.build(device)
    step.network.load_state_dict(torch.load(network_path, map_location=device, weights_only=True))
    step.eval()
    c = coupler
    dissipation = nat.NativeDissipation(c.mask.cpu(), nat.DISSIPATION).to(device)
    first, last = year_days(first_year, last_year)
    data = pool.TrainData(list(range(first_year - 1, last_year + 1)), grid, normalisation, device)
    loader = pool.DayLoader(data, pool.GridTables(grid, device), device)
    B, n_days = MEMBERS_PER_GPU, last - first
    members = rank * B + torch.arange(B)
    memory = data.true_start(torch.full((B,), first), c.to_grid)
    noise = PERTURBATION * torch.randn(B, 6, len(c.ocean_index), device=device) * (members != 0).to(device)[:, None, None]
    memory.last2 = memory.last2 + c.to_grid(noise.repeat(1, 2, 1))
    reduction = Reduction(c.cell_area, B, n_days)
    astray = torch.full((B,), -1, dtype=torch.long, device=device)
    peak = torch.empty(B, n_days, 6)
    peak_cell = torch.empty(B, n_days, 6, dtype=torch.int32)
    kept = [(first, memory.detach())] * 2            # (day, memory) at the start of the last two RESTART_DAYS periods
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    loader.request(torch.full((B,), first))
    for i, day in enumerate(range(first, last)):
        if i > 0 and i % RESTART_DAYS == 0:
            kept = [kept[1], (day, memory.detach())]
        day_inputs = loader.get()
        if day + 1 < last:
            loader.request(torch.full((B,), day + 1))
        flux_sum = torch.zeros(B, 2, len(c.ocean_index), dtype=torch.float64, device=device)
        for k in range(nat.STEPS_PER_DAY):
            inputs = pool.step_inputs(day_inputs, k)
            with torch.autocast("cuda", dtype=torch.float16):
                forcing, fluxes = c(memory.last2[:, -6:], inputs)
                pred = step(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes[:, nat.COLUMN_FLUXES])
            pred = dissipation(pred.float())                                                         # damp grid-scale noise
            memory = memory.advance(pred, inputs["steps"], c)
            flux_sum += fluxes[:, :2].double()
        mean, std = c.normalisation.state(inputs["steps"] - nat.STEPS_PER_DAY // 2)
        state = memory.ring[:, -1].double() * std + mean                                    # (B, 6, N) daily means
        reduction.add(i, day, torch.cat([state, flux_sum / nat.STEPS_PER_DAY], 1))
        latest = torch.nan_to_num(c.at_ocean(memory.last2[:, -6:]).abs().float(), nan=float("inf"))
        top, cell = latest.max(-1)
        peak[:, i], peak_cell[:, i] = top.cpu(), cell.int().cpu()
        z = c.at_ocean(memory.last2).abs().amax(dim=(1, 2)).float()
        new = ((~torch.isfinite(z)) | (z > nat.STATE_LIMIT)) & (astray < 0)
        astray = torch.where(new, torch.full_like(astray, day), astray)
        for b in torch.nonzero(new).flatten().tolist():
            restart_day, m = kept[0]
            torch.save({"day": day, "ring": memory.ring[b].cpu(), "restart_day": restart_day,
                        "restart": {"last2": m.last2[b].cpu(), "ring": m.ring[b].cpu(), "day_sum": m.day_sum[b].cpu(), "phase": m.phase}},
                       out / f"astray_member_{int(members[b]):03d}.pt")
        if rank == 0 and (i + 1) % 365 == 0:
            print(f"{i + 1} days in {time.time() - t0:.0f} s; astray on GPU 0: {int((astray >= 0).sum())} of {B}", flush=True)
    daily, monthly, months = reduction.finish()
    for b in range(B):
        torch.save({"daily": daily[b], "peak": peak[b], "peak_cell": peak_cell[b], "monthly": monthly[b].clone(), "first_day": first, "months": months,
                    "astray_day": int(astray[b]), "network": str(network_path), "dissipation": nat.DISSIPATION, "perturbation": PERTURBATION * (members[b] != 0).item(),
                    "globals": GLOBALS}, out / f"member_{int(members[b]):03d}.pt")
    if rank == 0:
        print(f"done: {world * B} members x {n_days} days in {(time.time() - t0) / 60:.1f} min", flush=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def accessom2(out, first_year, last_year):
    """ACCESS-OM2's daily means and the fluxes MOM applied, reduced as a member (from the ingested year files)."""
    grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
    first, last = year_days(first_year, last_year)
    reduction = Reduction(torch.from_numpy(grid.area), 1, last - first)
    i = 0
    for y in range(first_year, last_year + 1):
        data = torch.load(nat.NATIVE_CACHE / f"year_{y}.pt", weights_only=False, mmap=True)
        day0 = nat.year_start_step(y) // nat.STEPS_PER_DAY
        for k in range(data["daily"].shape[0]):
            fluxes = data["coupled"][k * nat.STEPS_PER_DAY:(k + 1) * nat.STEPS_PER_DAY, :2].double().mean(0)
            reduction.add(i, day0 + k, torch.cat([data["daily"][k].double(), fluxes])[None])
            i += 1
        print(f"{y} reduced", flush=True)
    daily, monthly, months = reduction.finish()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"daily": daily[0], "monthly": monthly[0].clone(), "first_day": first, "months": months, "astray_day": -1,
                "globals": GLOBALS}, out / "accessom2.pt")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == "accessom2":
        torch.set_num_threads(len(os.sched_getaffinity(0)))
        accessom2(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
