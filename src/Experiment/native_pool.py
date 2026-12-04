"""
Training the native (1.5-h) emulator from a POOL of its own free runs: FengWu's replay buffer at ACCESS-OM2's step.

Every training sample starts from a state the network drifted into by itself, at some date and some age (days since
the run left ACCESS-OM2's state), and is then rolled out WINDOW_DAYS days at the native 1.5-h step, the coupler on
the rollout's own state every step, and scored on DAILY means against ACCESS-OM2's daily means (the user's decision:
the coupler leakage is a property of the step, which stays at 1.5 h; sub-daily errors are accepted).

    Stage A, the pool (no gradients). Each GPU runs RUNS_PER_GPU free runs from ACCESS-OM2's state at random training
        days, for the current maximum age (STAGES, see below), and keeps every day's mean state (the network's 60-day memory)
        and, every POOL_STRIDE_DAYS, the state of its last two steps: a start. With 16 GPUs that is 128 runs covering
        the date x age plane. The pool lives in GPU memory (~14 GB at 4 years) and is rebuilt every POOL_EVERY epochs
        with the current weights, so its states are never more than POOL_EVERY epochs out of date.
        Training steps through STAGES (window length, gradient days, the pool's maximum age; age 0 = ACCESS-OM2's
        own state only) when the network is ready, not on a timetable: once validation has improved in the stage and then stopped (no gain of PLATEAU for PATIENCE epochs) and none of the
        current pool's runs went astray. If more than ASTRAY_FALLBACK of a new pool's runs go astray, it steps back.
    Stage B, training. A batch is BATCH_PER_GPU random pool starts (or ACCESS-OM2's own state, in proportion to the
        pool's age-0 entries). Each is rolled out the stage's window (40 days: 640 steps). Gradients flow through its gradient days of
        them, drawn at random every batch (the others run forward only): every day is scored, the gradient days teach
        (back-propagating through a subset of steps: Aurora, and the sparse-timestep emulators; see the docs). Each
        gradient step is recomputed in the backward pass instead of kept (torch.utils.checkpoint). The GPUs average
        their gradients (all_reduce) and Adam takes one step.

Data: the compact per-year files ingest_year writes (train_YYYY.pt: the coupler's per-step inputs and ACCESS-OM2's
daily means), copied by the job to each node's NVMe (TRAIN_CACHE), and the 3-hourly weather cache. The weather and
the per-step inputs of every window are gathered a day at a time on a background thread while the GPU works on the day before (DayLoader).

    srun ... python -m Experiment.native_pool            (in src/; jobs/native_pool_train.slurm)
"""

import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint as recompute_in_backward

from Emulator import UNet, field_loss, grid_row_length_km, spectral_loss
from .models import ForwardEmulator
from . import native as nat

DATA = Path("/software/projects/pawsey0364/txs156/OM2-emulator-data/data")
MONTHLY_PATH = DATA / "1deg_ocean_heat_emulator_data_v5.nc"
GRID_PATH = DATA / "ocean_grid_10.nc"
RESTORE_TARGET_PATH = DATA / "mom_inputs" / "salt_sfc_restore.nc"
WEATHER_PATH = DATA / "emulator_cache" / "coupler_weather_all_v1.pt"
TRAIN_CACHE = Path("/tmp/om2-native")             # the job copies train_YYYY.pt here (else read from NATIVE_CACHE)
RUN = nat.NATIVE_CACHE / "pool_run"

TRAIN_YEARS = (1970, 1980)
VALID_YEAR = 1981
WINDOW_DAYS = 40                  # the longest window, and validation's (Samudra scores 40 days)
BATCH_PER_GPU = 4
BATCHES_PER_EPOCH = 30            # gradient steps an epoch (each BATCH_PER_GPU x GPUs samples): ~7.5 min on 16 GPUs
EPOCHS = 100                      # 3,000 gradient steps
RUNS_PER_GPU = 8
POOL_STRIDE_DAYS = 5              # a pool start every this many days of a run
POOL_EVERY = 3                    # epochs between pool rebuilds (90 gradient steps)
STAGES = [                        # (window days, of which gradient days, the pool's maximum age): one stage on
    (5, 5, 0),                    # when the network is ready. Short windows first: a new network drifts far in 40
    (15, 5, 0),                   # days and is then taught mostly from states it should never reach (the first
    (40, 10, 0),                  # pilot's day-40 training error doubled in 90 steps); then the decided 40-day
    (40, 10, 90),                 # windows with gradients through 10 random days; then older pool starts.
    (40, 10, 365),
    (40, 10, 1460),
]
PATIENCE = 3                      # ready: validation has not improved by PLATEAU for this many epochs ...
PLATEAU = 0.02                    # ... (relative), and none of the current pool's runs went astray
ASTRAY_FALLBACK = 0.25            # step back an age if more than this fraction of a new pool's runs go astray
LR = 1e-4
CLIP_NORM = 1.0                   # gradient-norm clip: one 40-day window's gradient never throws the weights off
WARMUP_UPDATES = 50
SPECTRAL_WEIGHT = 2.0
WIDTH_MULTIPLIER = 4
SNAPSHOT_EVERY = 5                # epochs between saved copies of the network (RUN/networks)
VALID_STARTS = 16                 # validation: free rollouts of WINDOW_DAYS from ACCESS-OM2's state in VALID_YEAR
                                  # (one per GPU on 16 GPUs, so none waits)


# =========================================================================================================
# Data
# =========================================================================================================

class TrainData:
    """
    The training years on this GPU: ACCESS-OM2's daily means as z-scores (on the GPU, ~0.6 GB a year), the last two
    steps of every day (host, memory-mapped), the coupler's per-step inputs (host, memory-mapped; streamed a day at a
    time by DayLoader).
    """

    def __init__(self, years, grid, normalisation, device):
        self.grid, self.normalisation, self.device = grid, normalisation, device
        def path(y):
            local = TRAIN_CACHE / f"train_{y}.pt"
            return local if local.exists() else nat.NATIVE_CACHE / f"train_{y}.pt"
        self.years = {y: torch.load(path(y), weights_only=False, mmap=True) for y in years}
        self.first_day = nat.year_start_step(min(years)) // nat.STEPS_PER_DAY
        self.n_days = sum(d["daily"].shape[0] for d in self.years.values())
        daily = []
        for y in sorted(years):
            x = self.years[y]["daily"]
            days = torch.arange(x.shape[0]) + nat.year_start_step(y) // nat.STEPS_PER_DAY
            for k in range(0, len(days), 64):
                mean, std = normalisation.state((days[k:k + 64] * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1).to(device))
                daily.append(((x[k:k + 64].to(device).double() - mean) / std).float())
        self.daily_z = torch.cat(daily)                                       # (days, 6, N) on the GPU

    def day_z(self, days):
        """(B, 6, N) ACCESS-OM2's daily-mean z of global days (B,)."""
        return self.daily_z[torch.as_tensor(days, device=self.device) - self.first_day]

    def _where_day(self, day):
        y = int(nat.step_year(np.array([day * nat.STEPS_PER_DAY]))[0])
        return self.years[y], day - nat.year_start_step(y) // nat.STEPS_PER_DAY

    def true_start(self, days, to_grid):
        """NativeMemory of ACCESS-OM2 at the start of each global day (B,): its last two steps and 60 daily means."""
        last2 = []
        for d in torch.as_tensor(days).tolist():
            data, k = self._where_day(d - 1)
            last2.append(data["day_last2"][k])
        last2 = torch.stack(last2).to(self.device).double()                  # physical, (B, 12, N)
        steps = torch.as_tensor(days)[:, None] * nat.STEPS_PER_DAY + torch.tensor([-2, -1])
        mean, std = self.normalisation.state(steps.flatten().to(self.device))
        last2 = ((last2.view(-1, 6, last2.shape[-1]) - mean) / std).float().view(len(days), 12, -1)
        ring = torch.stack([self.day_z(torch.as_tensor(d) - nat.MEMORY_DAYS + torch.arange(nat.MEMORY_DAYS)) for d in torch.as_tensor(days).tolist()])
        return nat.NativeMemory(to_grid(last2), ring, torch.zeros_like(ring[:, 0], dtype=torch.float64), 0)

    def day_host(self, days):
        """The coupler's per-step inputs of global days (B,), on the host in pinned memory: rest (B, 16, 5, N) float32,
        aice (B, 16, N) float16, records (B, 5, 8, N) float16 (the day's 3-hourly JRA55-do records; a day never crosses
        a month or a year). Contiguous slices of the memory-mapped files: no per-step gathering on the CPU."""
        B, S, N = len(days), nat.STEPS_PER_DAY, self.grid.weather.shape[-1]
        rest = torch.empty(B, S, 5, N, dtype=torch.float32).pin_memory()
        aice = torch.empty(B, S, N, dtype=torch.float16).pin_memory()
        records = torch.empty(B, 5, nat.STEPS_PER_DAY // 2, N, dtype=torch.float16).pin_memory()
        first = torch.as_tensor(days) * S
        month = torch.searchsorted(self.grid.month_starts, first.contiguous(), right=True) - 1
        for b, d in enumerate(torch.as_tensor(days).tolist()):
            data, k = self._where_day(d)
            rest[b] = data["rest"][k * S:(k + 1) * S]
            aice[b] = data["aice"][k * S:(k + 1) * S]
            r0 = int(first[b] - self.grid.month_starts[month[b]]) // 2
            records[b] = self.grid.weather[int(month[b]), :, r0:r0 + S // 2]
        return {"days": torch.as_tensor(days), "rest": rest, "aice": aice, "records": records}


class GridTables:
    """The per-step inputs that are functions of the step alone, on the GPU: MOM's restoring target (monthly WOA13,
    linear between mid-months at each step's centre) and the month's top-cell mass."""

    def __init__(self, grid, device):
        months = np.arange(np.datetime64(f"{nat.FIRST_YEAR - 1}-12", "M"), np.datetime64("2020-01", "M"))
        start = (months.astype("datetime64[s]") - np.datetime64(f"{nat.FIRST_YEAR}-01-01T00:00", "s")).astype(np.float64)
        end = ((months + 1).astype("datetime64[s]") - np.datetime64(f"{nat.FIRST_YEAR}-01-01T00:00", "s")).astype(np.float64)
        self.middle = torch.tensor((start + end) / 2 / nat.STEP_SECONDS, device=device)          # in steps
        self.month_of_year = torch.tensor(months.astype(int) % 12, device=device)
        self.target = torch.from_numpy(grid.restore_target).to(device)                           # (12, N)
        self.month_starts = grid.month_starts.to(device)
        self.top_cell_mass = torch.as_tensor(grid.top_cell_mass).float().to(device)              # (M, N)

    def restoring_target(self, steps):
        centre = steps.double() + 0.5
        after = torch.searchsorted(self.middle, centre.contiguous(), right=True)
        w = ((centre - self.middle[after - 1]) / (self.middle[after] - self.middle[after - 1])).float()[..., None]
        return (1 - w) * self.target[self.month_of_year[after - 1]] + w * self.target[self.month_of_year[after]]

    def top_mass(self, steps):
        return self.top_cell_mass[torch.searchsorted(self.month_starts, steps.contiguous(), right=True) - 1]


class DayLoader:
    """One day's inputs for a batch, gathered on a background thread and copied on a side stream while the GPU works
    on the day before: request(days (B,)) then get() -> {key: (B, 16, ...)} on the GPU, every key of STEP_KEYS."""

    def __init__(self, data, tables, device):
        import concurrent.futures
        self.data, self.tables, self.device = data, tables, device
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream(device=device)
        self.pending = None

    def _load(self, days):
        host = self.data.day_host(days)
        with torch.cuda.stream(self.stream):
            out = {k: v.to(self.device, non_blocking=True) for k, v in host.items()}
            return out, self.stream.record_event()

    def request(self, days):
        self.pending = self.pool.submit(self._load, torch.as_tensor(days).cpu())

    def get(self):
        out, ready = self.pending.result()
        self.pending = None
        current = torch.cuda.current_stream(self.device)
        current.wait_event(ready)
        for v in out.values():
            v.record_stream(current)
        steps = out["days"][:, None] * nat.STEPS_PER_DAY + torch.arange(nat.STEPS_PER_DAY, device=self.device)
        records = out["records"][:, :, torch.arange(nat.STEPS_PER_DAY, device=self.device) // 2].permute(0, 2, 1, 3)
        return {"steps": steps, "records": records, "rest": out["rest"], "aice": out["aice"],
                "top_cell_mass": self.tables.top_mass(steps), "restoring_target": self.tables.restoring_target(steps)}


def step_inputs(day, k):
    """The coupler's inputs of step k of a loaded day."""
    return {name: value[:, k] for name, value in day.items()}


# =========================================================================================================
# The pool
# =========================================================================================================

class Pool:
    """
    This GPU's free runs (see the module docstring). After build(max_age):
        daily (R, A, 6, N) float16   each run's daily-mean z of its days 0 .. A-1 (day 0: its first day)
        last2 (R, J, 12, N) float16  each run's last two steps at the start of its days 0, POOL_STRIDE_DAYS, ...
        start_day (R,)               each run's first day (global);  valid (R,) the starts each run reached before it
                                     went astray (non-finite or |z| > STATE_LIMIT), if it did
    sample(B) -> (memory, first days, ages): pool starts, uniformly over every run's starts (age 0 included).
    """

    def __init__(self, data, coupler, step, n_runs, generator):
        self.data, self.coupler, self.step, self.n_runs, self.generator = data, coupler, step, n_runs, generator
        self.max_age = 0
        self.daily = self.last2 = self.start_day = self.valid = None

    @torch.no_grad()
    def build(self, max_age, allowed_days, loader):
        self.max_age = max_age
        R, c = self.n_runs, self.coupler
        if max_age == 0:
            self.daily = self.last2 = None
            return
        ok = allowed_days[allowed_days + max_age + WINDOW_DAYS <= allowed_days.max()]
        self.start_day = ok[torch.randint(len(ok), (R,), generator=self.generator)]
        J = (max_age - 1) // POOL_STRIDE_DAYS + 1          # starts at ages 0, 5, ... below max_age (each one is filled)
        N = len(c.ocean_index)
        self.daily = torch.empty(R, max_age, 6, N, dtype=torch.float16, device=c.mask.device)
        self.last2 = torch.empty(R, J, 12, N, dtype=torch.float16, device=c.mask.device)
        first_bad = torch.full((R,), J, dtype=torch.long, device=c.mask.device)
        memory = self.data.true_start(self.start_day, c.to_grid)
        loader.request(self.start_day)
        was_training = self.step.training
        self.step.eval()
        for a in range(max_age):
                day_inputs = loader.get()
                if a + 1 < max_age:
                    loader.request(self.start_day + a + 1)
                if a % POOL_STRIDE_DAYS == 0:
                    self.last2[:, a // POOL_STRIDE_DAYS] = c.at_ocean(memory.last2).half()
                for k in range(nat.STEPS_PER_DAY):
                    inputs = step_inputs(day_inputs, k)
                    with torch.autocast("cuda", dtype=torch.float16):
                        forcing, fluxes = c(memory.last2[:, -6:], inputs)
                        pred = self.step(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes[:, nat.COLUMN_FLUXES])
                    memory = memory.advance(pred.float(), inputs["steps"], c)
                self.daily[:, a] = memory.ring[:, -1].half()
                # checked on the GPU (no wait for the CPU every day): the first stride a run blew up in, if it did
                z = c.at_ocean(memory.last2).abs().amax(dim=(1, 2)).float()
                bad = (~torch.isfinite(z)) | (z > nat.STATE_LIMIT)
                first_bad = torch.where(bad & (first_bad == J), torch.full_like(first_bad, a // POOL_STRIDE_DAYS), first_bad)
        self.valid = first_bad.cpu()
        self.diagnostics = self.global_diagnostics()
        self.step.train(was_training)
        torch.clear_autocast_cache()

    @torch.no_grad()
    def global_diagnostics(self):
        """Every run's daily global values, and ACCESS-OM2's on the same days, (R, max_age, 6) float64 each: the ocean
        totals of the heat (J) and salt (psu kg) content, and the area-weighted means of SST, SSS, u and v."""
        c, R, A = self.coupler, self.n_runs, self.max_age
        weight = c.cell_area / c.cell_area.sum()
        total = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool, device=c.mask.device)
        own, truth = torch.empty(R, A, 6, dtype=torch.float64), torch.empty(R, A, 6, dtype=torch.float64)
        for a in range(A):
            days = self.start_day + a
            mean, std = c.normalisation.state((days * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1).to(c.mask.device))
            for out, z in ((own, self.daily[:, a].double()), (truth, self.data.day_z(days).double())):
                x = z * std + mean                                                     # (R, 6, N) physical
                out[:, a] = torch.where(total, (x * c.cell_area).sum(-1), (x * weight).sum(-1)).cpu()
        return {"own": own, "truth": truth}

    def sample(self, B, allowed_days):
        """B starts: (NativeMemory, first days (B,), ages (B,) days)."""
        c = self.coupler
        if self.max_age == 0:
            days = allowed_days[torch.randint(len(allowed_days), (B,), generator=self.generator)]
            return self.data.true_start(days, c.to_grid), days, torch.zeros(B, dtype=torch.long)
        entries = [(r, j) for r in range(self.n_runs) for j in range(int(self.valid[r]))]
        pick = [entries[i] for i in torch.randint(len(entries), (B,), generator=self.generator).tolist()]
        days = torch.tensor([int(self.start_day[r]) + j * POOL_STRIDE_DAYS for r, j in pick])
        ages = torch.tensor([j * POOL_STRIDE_DAYS for _, j in pick])
        last2, ring = [], []
        for (r, j), day, age in zip(pick, days.tolist(), ages.tolist()):
            if age == 0:
                last2.append(None)
            else:
                last2.append(c.to_grid(self.last2[r, j][None].float()))
            truth_days = torch.arange(day - nat.MEMORY_DAYS, day)
            own = truth_days >= int(self.start_day[r])
            z = self.data.day_z(truth_days)                                    # ACCESS-OM2's, replaced by the run's own
            if own.any():
                z[own.to(z.device)] = self.daily[r, (truth_days[own] - int(self.start_day[r])).to(z.device)].float()
            ring.append(z)
        truth = self.data.true_start(days, c.to_grid)
        grid_last2 = torch.cat([truth.last2[b:b + 1] if l is None else l for b, l in enumerate(last2)])
        memory = nat.NativeMemory(grid_last2, torch.stack(ring), torch.zeros_like(truth.day_sum), 0)
        return memory, days, ages


# =========================================================================================================
# One sample's window: forward at 1.5 h, daily means scored, gradients on the stage's gradient days
# =========================================================================================================

def window_loss(step, coupler, data, memory, days, loader, grad_days, losses, mask, area, input_noise=0.0,
                n_days=WINDOW_DAYS):
    """
    Roll each start n_days days on (the loader streams each day's inputs, prefetching the next) and score every
    day's mean against ACCESS-OM2's. Returns (the loss of the gradient days, with gradients; every day's loss,
    (n_days,) detached; the memory at the end). A gradient day's gradient stays inside its own 16 steps: the state it
    starts from is held fixed (detached), so no gradient runs back through a chain of days.
    """
    c = step.coupler

    def one_step(last2, blocks, inputs_list):
        inputs = dict(zip(STEP_KEYS, inputs_list))
        forcing, fluxes = c(last2[:, -6:], inputs)
        prior = torch.cat([c.to_grid(blocks[:, 0]), c.to_grid(blocks[:, 1]), last2], dim=1)
        return step(prior, forcing, inputs["steps"], fluxes[:, nat.COLUMN_FLUXES])

    grad_loss, every_day = 0.0, []
    loader.request(days)
    for day in range(n_days):
        day_inputs = loader.get()
        if day + 1 < n_days:
            loader.request(days + day + 1)
        with_grad = day in grad_days
        if with_grad:
            memory = memory.detach()
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        day_sum = 0.0
        with torch.set_grad_enabled(with_grad and torch.is_grad_enabled()):
            for k in range(nat.STEPS_PER_DAY):
                inputs = step_inputs(day_inputs, k)
                args = [inputs[key] for key in STEP_KEYS]
                with torch.autocast("cuda", dtype=torch.float16):
                    if with_grad:
                        pred = recompute_in_backward(one_step, memory.last2, blocks, args, use_reentrant=False)
                    else:
                        pred = one_step(memory.last2, blocks, args)
                pred = pred.float()
                day_sum = day_sum + c.physical(c.at_ocean(pred).double(), inputs["steps"])
                memory = memory.advance(pred, inputs["steps"], c)
            mean, std = c.normalisation.state(inputs["steps"] - nat.STEPS_PER_DAY // 2)
            day_z = c.to_grid(((day_sum / nat.STEPS_PER_DAY - mean) / std).float())
            truth = c.to_grid(data.day_z(days + day))
            loss = sum(weight * fn(pred_t=day_z, target_t=truth, mask=mask, area=area, n_members=1) for weight, fn in losses)
        every_day.append(loss.detach())
        if with_grad:
            grad_loss = grad_loss + loss / len(grad_days)
    return grad_loss, torch.stack(every_day), memory


STEP_KEYS = ["steps", "records", "rest", "aice", "top_cell_mass", "restoring_target"]


# =========================================================================================================
# Main
# =========================================================================================================

def setup():
    rank, world = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    local = int(os.environ.get("SLURM_LOCALID", 0))
    torch.cuda.set_device(local)
    if world > 1:
        os.environ.setdefault("MASTER_PORT", "29518")
        dist.init_process_group("nccl", rank=rank, world_size=world)
    return rank, world, torch.device("cuda", local)


def build(device):
    import xarray as xr
    grid = nat.Grid(MONTHLY_PATH, WEATHER_PATH, RESTORE_TARGET_PATH)
    normalisation = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False)).to(device)
    coupler = nat.NativeCoupler(grid, normalisation, device)
    # 4 states x 6 + 5 forcings; widths as the monthly network's 16 physical inputs
    unet = UNet(input_channel_count=4 * 6 + len(nat.FLUXES), output_channel_count=6, width_multiplier=WIDTH_MULTIPLIER,
                width_channel_count=16, vector_inputs=nat.NETWORK_VECTOR_INPUTS)
    with torch.no_grad():                       # persistence start: the network's change is 0 everywhere
        unet.dec3.conv.weight.zero_()
        unet.dec3.conv.bias.zero_()
    network = ForwardEmulator(unet, n_prognostic=6).to(memory_format=torch.channels_last)
    network.tendency_network.compile()
    step = nat.NativeStep(network, coupler).to(device)
    with xr.open_dataset(GRID_PATH) as g:
        row_length_km = grid_row_length_km(g["geolat_t"].values, g["geolon_t"].values)
    losses = [(1.0, lambda **k: field_loss(method="mse", **k)),
              (SPECTRAL_WEIGHT, spectral_loss(row_length_km=row_length_km, n_lon=grid.mask.shape[1]))]
    mask = torch.from_numpy(grid.mask.astype("float32")).to(device)
    area = torch.zeros(grid.mask.size, device=device)
    area[torch.from_numpy(grid.ocean_cells).to(device)] = torch.from_numpy(grid.area).float().to(device)
    return grid, normalisation, coupler, step, losses, mask, area.view(grid.mask.shape)


def allreduce_gradients(parameters, world):
    grads = [p.grad for p in parameters if p.grad is not None]
    flat = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(flat)
    flat /= world
    offset = 0
    for g in grads:
        g.copy_(flat[offset:offset + g.numel()].view_as(g))
        offset += g.numel()


def pool_astray(pool, device, world):
    """How many of the pool's runs, on all GPUs, went astray (non-finite or |z| > STATE_LIMIT) before max_age."""
    if pool.max_age == 0 or pool.valid is None:
        return 0
    n = torch.tensor(float((pool.valid < (pool.max_age - 1) // POOL_STRIDE_DAYS + 1).sum()), device=device)
    if world > 1:
        dist.all_reduce(n)
    return int(n)


def main():
    rank, world, device = setup()
    torch.manual_seed(1000 + rank)
    generator = torch.Generator().manual_seed(7919 * (rank + 1))
    t_start = time.time()
    grid, normalisation, coupler, step, losses, mask, area = build(device)
    years = list(range(TRAIN_YEARS[0], VALID_YEAR + 1))
    data = TrainData(years, grid, normalisation, device)
    loader = DayLoader(data, GridTables(grid, device), device)
    pool = Pool(data, coupler, step, RUNS_PER_GPU, generator)
    # Training starts: days with 60 days of memory before them, whose window ends inside the training years.
    first = nat.year_start_step(TRAIN_YEARS[0]) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS + 1
    last = (nat.year_start_step(TRAIN_YEARS[1]) + nat.ingested_steps(TRAIN_YEARS[1])) // nat.STEPS_PER_DAY - WINDOW_DAYS
    allowed = torch.arange(first, last)
    valid_days = nat.year_start_step(VALID_YEAR) // nat.STEPS_PER_DAY + torch.linspace(0, 360 - WINDOW_DAYS, VALID_STARTS).long()

    parameters = [p for p in step.network.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=LR)
    scaler = torch.amp.GradScaler("cuda")
    epoch0, updates = 0, 0
    level, best_valid, since_best, improved = 0, math.inf, 0, False   # the stage (STAGES[level]) and the readiness test
    checkpoint = RUN / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        step.network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        epoch0, updates = saved["epoch"] + 1, saved["updates"]
        level, best_valid, since_best, improved = saved["level"], saved["best_valid"], saved["since_best"], saved["improved"]
    if world > 1:                                # every GPU starts from rank 0's weights
        for p in step.network.parameters():
            dist.broadcast(p.data, 0)
    if rank == 0:
        RUN.mkdir(parents=True, exist_ok=True)
        print(f"setup {time.time() - t_start:.0f} s; {world} GPUs; training days {len(allowed)}; from epoch {epoch0}", flush=True)

    for epoch in range(epoch0, EPOCHS):
        t0 = time.time()
        rebuild = epoch == epoch0 or epoch % POOL_EVERY == 0 or STAGES[level][2] != pool.max_age
        while rebuild:
            max_age = STAGES[level][2]
            pool.build(max_age, allowed, loader)
            astray = pool_astray(pool, device, world)
            rebuild = max_age > 0 and astray > ASTRAY_FALLBACK * RUNS_PER_GPU * world
            if rebuild:                                 # not ready after all: back one age, and wait to be ready again
                level, best_valid, since_best, improved = level - 1, math.inf, 0, False
                if rank == 0:
                    print(f"epoch {epoch}: {astray} of {RUNS_PER_GPU * world} runs went astray at {max_age} days; "
                          f"back to stage {STAGES[level]}", flush=True)
            elif pool.start_day is not None and max_age > 0:
                # the pool's layout on the date x age plane, per GPU (plots; which runs blew up and when)
                (RUN / "pools").mkdir(parents=True, exist_ok=True)
                torch.save({"start_day": pool.start_day, "valid": pool.valid, "max_age": max_age, "stride": POOL_STRIDE_DAYS,
                            "epoch": epoch, **pool.diagnostics}, RUN / "pools" / f"epoch{epoch:03d}_gpu{rank:02d}.pt")
        window, n_grad, max_age = STAGES[level]
        t_pool = time.time() - t0
        losses_epoch, skipped, norms = [], 0, []
        for b in range(BATCHES_PER_EPOCH):
            memory, days, ages = pool.sample(BATCH_PER_GPU, allowed)
            # the same random gradient days on every GPU (a shared seed), so their work is balanced
            grad_days = set(torch.randperm(window, generator=torch.Generator().manual_seed(epoch * 1000 + b))[:n_grad].tolist())
            for group in optimizer.param_groups:
                group["lr"] = LR * min(1.0, (updates + 1) / WARMUP_UPDATES)
            loss, every_day, _ = window_loss(step, coupler, data, memory, days, loader, grad_days, losses, mask, area,
                                             n_days=window)
            bad = (~torch.isfinite(loss.detach())).float()
            if world > 1:
                dist.all_reduce(bad)
            optimizer.zero_grad(set_to_none=True)
            if bad > 0:
                skipped += 1
            else:
                scaler.scale(loss).backward()
                if world > 1:
                    allreduce_gradients(parameters, world)
                scaler.unscale_(optimizer)
                norms.append(float(torch.nn.utils.clip_grad_norm_(parameters, CLIP_NORM)))
                scaler.step(optimizer)
                scaler.update()
            torch.clear_autocast_cache()
            updates += 1
            losses_epoch.append(every_day)
        t_train = time.time() - t0 - t_pool

        # Validation: ACCESS-OM2's state on VALID_STARTS days of VALID_YEAR, WINDOW_DAYS free, every day scored.
        valid = None
        with torch.no_grad():
            per_gpu = valid_days[rank::world] if world > 1 else valid_days
            if len(per_gpu):
                vmemory = data.true_start(per_gpu, coupler.to_grid)
                _, vdays, _ = window_loss(step, coupler, data, vmemory, per_gpu, loader, set(), losses, mask, area)
                valid = vdays
        train_days = torch.stack(losses_epoch).mean(0)                       # (window,)
        valid_days_loss = valid if valid is not None else torch.full((WINDOW_DAYS,), float("nan"), device=device)
        if world > 1:
            dist.all_reduce(train_days)
            train_days /= world
            counted = torch.tensor(float(valid is not None), device=device)
            dist.all_reduce(counted)
            valid_days_loss = torch.nan_to_num(valid_days_loss)
            dist.all_reduce(valid_days_loss)
            valid_days_loss /= counted.clamp(min=1)
        # Ready for older starts? (the same numbers on every GPU, so every GPU decides the same)
        valid_mean = float(valid_days_loss.mean())
        if valid_mean < best_valid * (1 - PLATEAU):
            improved = improved or best_valid < math.inf     # better than the stage's first epoch, not merely first
            best_valid, since_best = valid_mean, 0
        else:
            since_best += 1
        # ready: validation improved in this stage and has since stopped improving (getting worse is not ready)
        ready = improved and since_best >= PATIENCE and level + 1 < len(STAGES) and astray == 0
        if ready:
            level, best_valid, since_best, improved = level + 1, math.inf, 0, False
        if rank == 0:
            row = {"epoch": epoch, "updates": updates, "max_age_days": max_age, "pool_s": round(t_pool), "train_s": round(t_train),
                   "train_loss": float(train_days.mean()), "train_day1": float(train_days[0]), "train_last_day": float(train_days[-1]),
                   "valid_loss": float(valid_days_loss.mean()), "valid_day1": float(valid_days_loss[0]),
                   "valid_day10": float(valid_days_loss[9]), "valid_day40": float(valid_days_loss[-1]), "skipped": skipped,
                   "grad_norm_median": float(np.median(norms)) if norms else float("nan"),
                   "grad_norm_max": max(norms) if norms else float("nan"),
                   "pool_astray_runs": astray, "window_days": window,
                   "next_stage": "/".join(map(str, STAGES[level]))}
            print(row, flush=True)
            with open(RUN / "epochs.csv", "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            torch.save({"network": step.network.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "updates": updates,
                        "level": level, "best_valid": best_valid, "since_best": since_best, "improved": improved}, str(checkpoint) + ".tmp")
            os.replace(str(checkpoint) + ".tmp", checkpoint)
            if (epoch + 1) % SNAPSHOT_EVERY == 0:   # the network along the way, for convergence checks of the diagnostics
                (RUN / "networks").mkdir(exist_ok=True)
                torch.save(step.network.state_dict(), RUN / "networks" / f"updates{updates:05d}.pt")
    if rank == 0:
        torch.save(step.network.state_dict(), RUN / "network.pt")
        print(f"done: {EPOCHS} epochs in {(time.time() - t_start) / 3600:.2f} h", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
