"""
Training the native (1.5-h) emulator from a POOL of its own free runs: FengWu's replay buffer at ACCESS-OM2's step.

Every training sample starts from a state the network drifted into by itself, at some date and some age (days since
the run left ACCESS-OM2's state), and is then rolled out WINDOW_DAYS days at the native 1.5-h step, the coupler on
the rollout's own state every step, and scored on DAILY means against ACCESS-OM2's daily means (the user's decision:
the coupler leakage is a property of the step, which stays at 1.5 h; sub-daily errors are accepted).

    Stage A, the pool (no gradients). Each GPU runs RUNS_PER_GPU free runs from ACCESS-OM2's state at random training
        days, for the current maximum age (AGE_SCHEDULE), and keeps every day's mean state (the network's 60-day memory)
        and, every POOL_STRIDE_DAYS, the state of its last two steps: a start. With 16 GPUs that is 128 runs covering
        the date x age plane. The pool lives in GPU memory (~14 GB at 4 years) and is rebuilt every POOL_EVERY epochs
        with the current weights, so its states are never more than POOL_EVERY epochs out of date.
    Stage B, training. A batch is BATCH_PER_GPU random pool starts (or ACCESS-OM2's own state, in proportion to the
        pool's age-0 entries). Each is rolled out WINDOW_DAYS days (640 steps). Gradients flow through GRAD_DAYS of
        them, drawn at random every batch (the others run forward only): every day is scored, the gradient days teach
        (back-propagating through a subset of steps: Aurora, and the sparse-timestep emulators; see the docs). Each
        gradient step is recomputed in the backward pass instead of kept (torch.utils.checkpoint). The GPUs average
        their gradients (all_reduce) and Adam takes one step.

Data: the compact per-year files ingest_year writes (train_YYYY.pt: the coupler's per-step inputs and ACCESS-OM2's
daily means), copied by the job to each node's NVMe (TRAIN_CACHE), and the 3-hourly weather cache. The weather and
the per-step inputs of every window are gathered on a background thread while the GPU works (WindowLoader).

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
WINDOW_DAYS = 40                  # scored days per sample (Samudra scores 40 days)
GRAD_DAYS = 10                    # of which this many, at random, carry gradients
BATCH_PER_GPU = 4
BATCHES_PER_EPOCH = 2             # x BATCH_PER_GPU x GPUs samples an epoch (128 on 16 GPUs: ~the training months)
EPOCHS = 100
RUNS_PER_GPU = 8
POOL_STRIDE_DAYS = 5              # a pool start every this many days of a run
POOL_EVERY = 10                   # epochs between pool rebuilds
AGE_SCHEDULE = {0: 0, 10: 90, 20: 365, 40: 1460}   # {first epoch: the pool's maximum age, days}
LR = 1e-4
WARMUP_UPDATES = 50
SPECTRAL_WEIGHT = 2.0
WIDTH_MULTIPLIER = 4
VALID_STARTS = 4                  # validation: free rollouts of WINDOW_DAYS from ACCESS-OM2's state in VALID_YEAR


# =========================================================================================================
# Data
# =========================================================================================================

class TrainData:
    """
    The training years on this GPU: ACCESS-OM2's daily means as z-scores (on the GPU, ~0.6 GB a year), the last two
    steps of every day (host, memory-mapped), the coupler's per-step inputs (host, memory-mapped; gathered per window
    by WindowLoader).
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

    def window(self, first_steps, n_steps, pin):
        """The coupler's inputs of n_steps consecutive steps from each first step (B,): (B, n_steps, ...) tensors on the
        host (pinned if `pin`), sliced contiguously from the year files and the weather cache."""
        rest, aice = [], []
        for s0 in first_steps.tolist():
            pieces_r, pieces_a, s, end = [], [], s0, s0 + n_steps
            while s < end:
                y = int(nat.step_year(np.array([s]))[0])
                data = self.years[y]
                k0 = s - data["first_step"]
                k1 = min(end - data["first_step"], data["rest"].shape[0])
                pieces_r.append(data["rest"][k0:k1])
                pieces_a.append(data["aice"][k0:k1])
                s += k1 - k0
            rest.append(torch.cat(pieces_r))
            aice.append(torch.cat(pieces_a))
        steps = first_steps[:, None] + torch.arange(n_steps)
        month, record = nat.jra_record(steps.flatten(), self.grid.month_starts)
        month, record = month.view(steps.shape), record.view(steps.shape)
        records = torch.empty(len(first_steps), n_steps, 5, self.grid.weather.shape[-1], dtype=torch.float16)
        for b in range(len(first_steps)):
            for m in torch.unique(month[b]).tolist():
                where = month[b] == m
                r = record[b][where]
                block = self.grid.weather[m, :, int(r.min()):int(r.max()) + 1]            # (5, n_records, N)
                records[b, where] = block[:, r - int(r.min())].permute(1, 0, 2)
        out = {"steps": steps, "rest": torch.stack(rest), "aice": torch.stack(aice), "records": records,
               "top_cell_mass": nat.step_top_cell_mass(self.grid, steps.flatten()).view(*steps.shape, -1),
               "restoring_target": torch.from_numpy(self.grid.restoring_target(steps.flatten().numpy())).view(*steps.shape, -1)}
        return {k: (v.pin_memory() if pin else v) for k, v in out.items()}


class WindowLoader:
    """TrainData.window on a background thread, copied to the GPU on a side stream: request(first_steps, n) then
    get() -> dict of (B, n, ...) GPU tensors."""

    def __init__(self, data, device):
        import concurrent.futures
        self.data, self.device = data, device
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream(device=device)
        self.pending = None

    def _load(self, first_steps, n):
        host = self.data.window(first_steps, n, pin=True)
        with torch.cuda.stream(self.stream):
            out = {k: v.to(self.device, non_blocking=True) for k, v in host.items()}
            return out, self.stream.record_event()

    def request(self, first_steps, n):
        self.pending = self.pool.submit(self._load, torch.as_tensor(first_steps).cpu(), n)

    def get(self):
        out, ready = self.pending.result()
        current = torch.cuda.current_stream(self.device)
        current.wait_event(ready)
        for v in out.values():
            v.record_stream(current)
        return out


def step_inputs(window, k):
    """The coupler's inputs of step k of a window."""
    return {name: value[:, k] for name, value in window.items()}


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
        J = max_age // POOL_STRIDE_DAYS + 1
        N = len(c.ocean_index)
        self.daily = torch.empty(R, max_age, 6, N, dtype=torch.float16, device=c.mask.device)
        self.last2 = torch.empty(R, J, 12, N, dtype=torch.float16, device=c.mask.device)
        self.valid = torch.full((R,), J, dtype=torch.long)
        memory = self.data.true_start(self.start_day, c.to_grid)
        chunk = 5                                                             # days per window load
        loader.request(self.start_day * nat.STEPS_PER_DAY, chunk * nat.STEPS_PER_DAY)
        was_training = self.step.training
        self.step.eval()
        for d0 in range(0, max_age, chunk):
            window = loader.get()
            n_days = min(chunk, max_age - d0)
            if d0 + chunk < max_age:
                loader.request((self.start_day + d0 + chunk) * nat.STEPS_PER_DAY, chunk * nat.STEPS_PER_DAY)
            for day in range(n_days):
                a = d0 + day
                if a % POOL_STRIDE_DAYS == 0:
                    self.last2[:, a // POOL_STRIDE_DAYS] = c.at_ocean(memory.last2).half()
                for k in range(nat.STEPS_PER_DAY):
                    inputs = step_inputs(window, day * nat.STEPS_PER_DAY + k)
                    with torch.autocast("cuda", dtype=torch.float16):
                        forcing, fluxes = c(memory.last2[:, -6:], inputs)
                        pred = self.step(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes[:, nat.COLUMN_FLUXES])
                    memory = memory.advance(pred.float(), inputs["steps"], c)
                self.daily[:, a] = memory.ring[:, -1].half()
                z = c.at_ocean(memory.last2).abs().amax(dim=(1, 2)).float().cpu()
                bad = (~torch.isfinite(z)) | (z > nat.STATE_LIMIT)
                self.valid = torch.where(bad & (self.valid == J), torch.full_like(self.valid, a // POOL_STRIDE_DAYS), self.valid)
        self.step.train(was_training)
        torch.clear_autocast_cache()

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
# One sample's window: forward at 1.5 h, daily means scored, gradients on GRAD_DAYS days
# =========================================================================================================

def window_loss(step, coupler, data, memory, days, window, grad_days, losses, mask, area, input_noise=0.0):
    """
    Roll each start WINDOW_DAYS days on (window: the inputs of all its steps) and score every day's mean against
    ACCESS-OM2's. Returns (the loss of the gradient days, with gradients; every day's loss, (WINDOW_DAYS,) detached).
    """
    c = step.coupler

    def one_step(last2, blocks, inputs_list):
        inputs = dict(zip(STEP_KEYS, inputs_list))
        forcing, fluxes = c(last2[:, -6:], inputs)
        prior = torch.cat([c.to_grid(blocks[:, 0]), c.to_grid(blocks[:, 1]), last2], dim=1)
        return step(prior, forcing, inputs["steps"], fluxes[:, nat.COLUMN_FLUXES])

    grad_loss, every_day = 0.0, []
    for day in range(WINDOW_DAYS):
        with_grad = day in grad_days
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        day_sum = 0.0
        with torch.set_grad_enabled(with_grad and torch.is_grad_enabled()):
            for k in range(nat.STEPS_PER_DAY):
                inputs = step_inputs(window, day * nat.STEPS_PER_DAY + k)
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
                width_channel_count=16)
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


def main():
    rank, world, device = setup()
    torch.manual_seed(1000 + rank)
    generator = torch.Generator().manual_seed(7919 * (rank + 1))
    t_start = time.time()
    grid, normalisation, coupler, step, losses, mask, area = build(device)
    years = list(range(TRAIN_YEARS[0], VALID_YEAR + 1))
    data = TrainData(years, grid, normalisation, device)
    loader = WindowLoader(data, device)
    pool = Pool(data, coupler, step, RUNS_PER_GPU, generator)
    # Training starts: days with 60 days of memory before them, whose window ends inside the training years.
    first = nat.year_start_step(TRAIN_YEARS[0]) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS + 1
    last = (nat.year_start_step(TRAIN_YEARS[1]) + nat.steps_in_year(TRAIN_YEARS[1])) // nat.STEPS_PER_DAY - WINDOW_DAYS
    allowed = torch.arange(first, last)
    valid_days = nat.year_start_step(VALID_YEAR) // nat.STEPS_PER_DAY + torch.linspace(0, 360 - WINDOW_DAYS, VALID_STARTS).long()

    parameters = [p for p in step.network.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=LR)
    scaler = torch.amp.GradScaler("cuda")
    epoch0, updates = 0, 0
    checkpoint = RUN / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        step.network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        epoch0, updates = saved["epoch"] + 1, saved["updates"]
    if world > 1:                                # every GPU starts from rank 0's weights
        for p in step.network.parameters():
            dist.broadcast(p.data, 0)
    if rank == 0:
        RUN.mkdir(parents=True, exist_ok=True)
        print(f"setup {time.time() - t_start:.0f} s; {world} GPUs; training days {len(allowed)}; from epoch {epoch0}", flush=True)

    for epoch in range(epoch0, EPOCHS):
        t0 = time.time()
        max_age = AGE_SCHEDULE[max(e for e in AGE_SCHEDULE if e <= epoch)]
        if epoch == epoch0 or epoch % POOL_EVERY == 0 or max_age != pool.max_age:
            pool.build(max_age, allowed, loader)
        t_pool = time.time() - t0
        losses_epoch, skipped = [], 0
        memory, days, ages = pool.sample(BATCH_PER_GPU, allowed)
        loader.request(days * nat.STEPS_PER_DAY, WINDOW_DAYS * nat.STEPS_PER_DAY)
        for b in range(BATCHES_PER_EPOCH):
            window = loader.get()
            if b + 1 < BATCHES_PER_EPOCH:
                next_memory, next_days, next_ages = pool.sample(BATCH_PER_GPU, allowed)
                loader.request(next_days * nat.STEPS_PER_DAY, WINDOW_DAYS * nat.STEPS_PER_DAY)
            # the same random gradient days on every GPU (a shared seed), so their work is balanced
            grad_days = set(torch.randperm(WINDOW_DAYS, generator=torch.Generator().manual_seed(epoch * 1000 + b))[:GRAD_DAYS].tolist())
            for group in optimizer.param_groups:
                group["lr"] = LR * min(1.0, (updates + 1) / WARMUP_UPDATES)
            loss, every_day, _ = window_loss(step, coupler, data, memory, days, window, grad_days, losses, mask, area)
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
                scaler.step(optimizer)
                scaler.update()
            torch.clear_autocast_cache()
            updates += 1
            losses_epoch.append(every_day)
            if b + 1 < BATCHES_PER_EPOCH:
                memory, days, ages = next_memory, next_days, next_ages
        t_train = time.time() - t0 - t_pool

        # Validation: ACCESS-OM2's state on VALID_STARTS days of VALID_YEAR, WINDOW_DAYS free, every day scored.
        valid = None
        with torch.no_grad():
            per_gpu = valid_days[rank::world] if world > 1 else valid_days
            if len(per_gpu):
                vmemory = data.true_start(per_gpu, coupler.to_grid)
                loader.request(per_gpu * nat.STEPS_PER_DAY, WINDOW_DAYS * nat.STEPS_PER_DAY)
                _, vdays, _ = window_loss(step, coupler, data, vmemory, per_gpu, loader.get(), set(), losses, mask, area)
                valid = vdays
        train_days = torch.stack(losses_epoch).mean(0)                       # (WINDOW_DAYS,)
        valid_days_loss = valid if valid is not None else torch.full((WINDOW_DAYS,), float("nan"), device=device)
        if world > 1:
            dist.all_reduce(train_days)
            train_days /= world
            counted = torch.tensor(float(valid is not None), device=device)
            dist.all_reduce(counted)
            valid_days_loss = torch.nan_to_num(valid_days_loss)
            dist.all_reduce(valid_days_loss)
            valid_days_loss /= counted.clamp(min=1)
        if rank == 0:
            row = {"epoch": epoch, "updates": updates, "max_age_days": max_age, "pool_s": round(t_pool), "train_s": round(t_train),
                   "train_loss": float(train_days.mean()), "train_day1": float(train_days[0]), "train_day40": float(train_days[-1]),
                   "valid_loss": float(valid_days_loss.mean()), "valid_day1": float(valid_days_loss[0]),
                   "valid_day10": float(valid_days_loss[9]), "valid_day40": float(valid_days_loss[-1]), "skipped": skipped,
                   "pool_astray_runs": int((pool.valid < (pool.max_age // POOL_STRIDE_DAYS + 1)).sum()) if pool.valid is not None else 0}
            print(row, flush=True)
            with open(RUN / "epochs.csv", "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            torch.save({"network": step.network.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "updates": updates}, str(checkpoint) + ".tmp")
            os.replace(str(checkpoint) + ".tmp", checkpoint)
    if rank == 0:
        torch.save(step.network.state_dict(), RUN / "network.pt")
        print(f"done: {EPOCHS} epochs in {(time.time() - t_start) / 3600:.2f} h", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
