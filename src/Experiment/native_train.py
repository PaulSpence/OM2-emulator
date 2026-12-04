"""
One training increment of the native emulator (native.py), on every GPU of the job (srun, one process per GPU).

Started by jobs/native_pipeline.slurm whenever a new rerun year has been ingested: it carries on from the last
checkpoint (or starts the network as persistence), trains for MINUTES of wall clock on every ingested training year,
with the newest year drawn as often as all the others together, and saves the checkpoint and a log. The training
keeps up with the rerun: ACCESS-OM2 makes a model year every 1-2 hours, an increment takes ~15 minutes.

Each update: every GPU's PersistentRollouts score their next WINDOW steps against ACCESS-OM2 (area-weighted MSE +
SPECTRAL_WEIGHT x the spectral loss, all six variables, every step), with the coupler on the rollout's own state
every step and gradients through all of it, then carry on from the end. The rollouts' maximum age grows with the
updates done in all increments so far (MAX_AGE_DAYS after AGE_RAMP_UPDATES), and the window from 1 step to a day.

    python -m Experiment.native_train            (in src/, under srun)
"""

import csv
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from Emulator import UNet, field_loss, grid_row_length_km, spectral_loss
from .models import ForwardEmulator
from . import native as nat

DATA = Path("/software/projects/pawsey0364/txs156/OM2-emulator-data/data")
MONTHLY_PATH = DATA / "1deg_ocean_heat_emulator_data_v5.nc"       # the grid: ocean mask, cell areas
GRID_PATH = DATA / "ocean_grid_10.nc"                              # cell-centre coordinates (spectral loss)
RESTORE_TARGET_PATH = DATA / "mom_inputs" / "salt_sfc_restore.nc"
WEATHER_PATH = DATA / "emulator_cache" / "coupler_weather_all_v1.pt"
RUN = nat.NATIVE_CACHE / "run"

TRAIN_YEARS = (1970, 2000)     # 2001 validates; 2005-2018 are the test, never trained on
VALID_YEAR = 2001
MINUTES = float(os.environ.get("NATIVE_MINUTES", 15))
ROLLOUTS_PER_GPU = 8
WINDOWS = {0: 1, 300: 4, 1500: 8, 4000: 16}     # {updates done (all increments): scored steps per update}; divide 16
MAX_AGE_DAYS = 1460            # the monthly training's 48 free months
AGE_RAMP_UPDATES = 20000       # updates over which the maximum age grows from 0 to MAX_AGE_DAYS
LR = 1e-4
WARMUP_UPDATES = 100
SPECTRAL_WEIGHT = 2.0
WIDTH_MULTIPLIER = 4
VALID_DAYS = (1, 10, 30)       # validation: rms error after these days from ACCESS-OM2's state, 2001


class Window(torch.nn.Module):
    """One update's rollout as one module call (DDP averages the gradients once, after it): from the rollouts'
    memory, every step the coupler on the rollout's own state, the step, the loss against ACCESS-OM2."""

    def __init__(self, step, coupler, losses, mask, area):
        super().__init__()
        self.step, self.coupler, self.losses = step, coupler, losses
        self.register_buffer("mask", mask, persistent=False)
        self.register_buffer("area", area, persistent=False)

    def forward(self, memory, inputs_per_step):
        loss = 0.0
        for inputs in inputs_per_step:
            forcing, fluxes = self.coupler(memory.last2[:, -6:], inputs)
            pred = self.step(memory.prior(self.coupler.to_grid), forcing, inputs["steps"], fluxes[:, nat.COLUMN_FLUXES])
            mean, std = self.coupler.normalisation.state(inputs["steps"])
            truth = self.coupler.to_grid(((inputs["truth"] - mean) / std).float())
            for weight, loss_function in self.losses:
                loss = loss + weight * loss_function(pred_t=pred.float(), target_t=truth, mask=self.mask, area=self.area,
                                                     n_members=1) / len(inputs_per_step)
            memory = memory.advance(pred, inputs["steps"], self.coupler)
        return loss, memory


def setup_distributed():
    rank, world = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    local = int(os.environ.get("SLURM_LOCALID", 0))
    torch.cuda.set_device(local)
    if world > 1:
        os.environ.setdefault("MASTER_PORT", "29517")
        dist.init_process_group("nccl", rank=rank, world_size=world)
    return rank, world, torch.device("cuda", local)


def build(device):
    import xarray as xr
    grid = nat.Grid(MONTHLY_PATH, WEATHER_PATH, RESTORE_TARGET_PATH)
    normalisation = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False)).to(device)
    coupler = nat.NativeCoupler(grid, normalisation, device)
    # 4 states x 6 + 5 forcings; widths as the monthly network's 16 physical inputs (2 states + 4 forcings)
    n_inputs, n_width = 4 * 6 + len(nat.FLUXES), 16
    unet = UNet(input_channel_count=n_inputs, output_channel_count=6, width_multiplier=WIDTH_MULTIPLIER,
                width_channel_count=n_width, vector_inputs=nat.NETWORK_VECTOR_INPUTS)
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
    area = torch.from_numpy((grid.mask * 0).astype("float32")).to(device)
    area.view(-1)[torch.from_numpy(grid.ocean_cells).to(device)] = torch.from_numpy(grid.area).float().to(device)
    return grid, normalisation, coupler, step, Window(step, coupler, losses, mask, area).to(device)


def window_steps(updates):
    return WINDOWS[max(u for u in WINDOWS if u <= updates)]


def max_age_steps(updates):
    return int(MAX_AGE_DAYS * nat.STEPS_PER_DAY * min(1.0, updates / AGE_RAMP_UPDATES))


def training_days(years):
    """The days a rollout may start on (global day index), with 60 days of memory before them, and the newest year's
    days repeated so that it is drawn as often as all the others together."""
    first_day = nat.year_start_step(min(years)) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS + 1
    days = torch.arange(first_day, (nat.year_start_step(max(years)) + nat.ingested_steps(max(years))) // nat.STEPS_PER_DAY - 1)
    newest = days[days >= nat.year_start_step(max(years)) // nat.STEPS_PER_DAY]
    if len(years) > 1:
        days = torch.cat([days, newest.repeat(max(1, (len(days) - len(newest)) // max(1, len(newest))))])
    return days


@torch.no_grad()
def validate(step, coupler, data, device, rows=8):
    """Area-weighted rms error (z) of every variable after VALID_DAYS days from ACCESS-OM2's state, rows starts in
    VALID_YEAR spread over the year."""
    # from day 61 of the year on: ACCESS-OM2's 60 days of memory before each start are then in the same year or the
    # year before it (both ingested)
    first_day = nat.year_start_step(VALID_YEAR) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS + 1 + torch.linspace(0, 360 - nat.MEMORY_DAYS - max(VALID_DAYS), rows).long()
    first = first_day * nat.STEPS_PER_DAY
    memory = data.true_memory(first, device, coupler.to_grid, coupler.at_ocean)
    weight = coupler.cell_area / coupler.cell_area.sum()
    out = {}
    for k in range(max(VALID_DAYS) * nat.STEPS_PER_DAY):
        steps = first + k
        inputs = data.inputs(steps, device)
        forcing, fluxes = coupler(memory.last2[:, -6:], inputs)
        pred = step(memory.prior(coupler.to_grid), forcing, inputs["steps"], fluxes[:, nat.COLUMN_FLUXES])
        memory = memory.advance(pred, inputs["steps"], coupler)
        if (k + 1) % nat.STEPS_PER_DAY == 0 and (k + 1) // nat.STEPS_PER_DAY in VALID_DAYS:
            mean, std = coupler.normalisation.state(inputs["steps"])
            error = coupler.at_ocean(pred).double() - (data.truth(steps, device) - mean) / std
            out[(k + 1) // nat.STEPS_PER_DAY] = ((error.double() ** 2 * weight).sum(-1).mean(0).sqrt()).tolist()
    return out


def main():
    rank, world, device = setup_distributed()
    torch.manual_seed(1000 + rank)
    started = time.time()
    years = sorted(int(p.stem[5:]) for p in nat.NATIVE_CACHE.glob("year_*.pt"))
    train_years = [y for y in years if TRAIN_YEARS[0] <= y <= TRAIN_YEARS[1]]
    if not train_years or (RUN / f"network_after_{max(train_years)}.pt").exists():
        if rank == 0:
            print(f"nothing new to train on (newest training year {max(train_years, default=None)})", flush=True)
        return
    grid, normalisation, coupler, step, window = build(device)
    data = nat.StepData(years, grid, normalisation, cache=nat.NATIVE_CACHE)
    model = torch.nn.parallel.DistributedDataParallel(window, device_ids=[device.index], broadcast_buffers=False) if world > 1 else window
    optimizer = torch.optim.Adam(step.network.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda")
    state = {"updates": 0, "increments": 0, "log": []}
    checkpoint = RUN / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        step.network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
    start_days = training_days(train_years)
    last_step = nat.year_start_step(max(train_years)) + nat.ingested_steps(max(train_years)) - 1
    rollouts = nat.PersistentRollouts(data, ROLLOUTS_PER_GPU, 1, device, coupler.to_grid, coupler.at_ocean,
                                      torch.Generator().manual_seed(state["updates"] * 997 + rank))
    rollouts.start(start_days, max_age_steps(state["updates"]))
    prefetch = nat.StepPrefetcher(data, device)
    n = window_steps(state["updates"])
    prefetch.request(rollouts.next_steps(n))
    deadline = started + 60 * MINUTES
    log, updates_here, astray, skipped = [], 0, 0, 0
    if rank == 0:
        print(f"increment {state['increments'] + 1}: years {train_years[0]}-{train_years[-1]} ({len(train_years)}), "
              f"{state['updates']} updates so far; setup {time.time() - started:.0f} s", flush=True)
    while True:
        # Every GPU stops at the same update: the deadline as rank 0 sees it.
        stop = torch.tensor(float(time.time() > deadline - 90), device=device)   # ~90 s left for the validation
        if world > 1:
            dist.broadcast(stop, 0)
        if stop > 0:
            break
        t0 = time.time()
        for group in optimizer.param_groups:
            group["lr"] = LR * min(1.0, (state["updates"] + 1) / WARMUP_UPDATES)
        inputs = prefetch.get()
        with torch.autocast("cuda", dtype=torch.float16):
            loss, memory = model(rollouts.memory, inputs)
        n_next = window_steps(state["updates"] + 1)
        astray += rollouts.carry_on(memory, n, max_age_steps(state["updates"]), start_days, last_step, n_next)
        prefetch.request(rollouts.next_steps(n_next))
        bad = (~torch.isfinite(loss.detach())).float()
        if world > 1:
            dist.all_reduce(bad)
        optimizer.zero_grad(set_to_none=True)
        if bad > 0:
            skipped += 1                       # every GPU skips this update together
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        torch.clear_autocast_cache()
        state["updates"] += 1
        updates_here += 1
        n = n_next
        if updates_here % 50 == 0:
            value = loss.detach()
            if world > 1:
                dist.all_reduce(value)
                value /= world
            log.append({"update": state["updates"], "loss": float(value), "window": n,
                        "max_age_days": max_age_steps(state["updates"]) / nat.STEPS_PER_DAY,
                        "oldest_rollout_days": int(rollouts.age.max()) / nat.STEPS_PER_DAY,
                        "seconds_per_update": time.time() - t0, "restarts": rollouts.restarts, "astray": astray,
                        "skipped": skipped})
            if rank == 0:
                print(log[-1], flush=True)
    state["increments"] += 1
    valid = validate(step, coupler, data, device) if VALID_YEAR in years and rank == 0 else None
    if rank == 0:
        RUN.mkdir(parents=True, exist_ok=True)
        state["log"].append({"increment": state["increments"], "years": train_years, "updates": updates_here,
                             "minutes": (time.time() - started) / 60, "valid": valid, "astray": astray, "skipped": skipped})
        torch.save({"network": step.network.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, str(checkpoint) + ".tmp")
        os.replace(str(checkpoint) + ".tmp", checkpoint)
        torch.save(step.network.state_dict(), RUN / f"network_after_{max(train_years)}.pt")
        with open(RUN / "updates.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log[0]) if log else ["update"])
            if f.tell() == 0:
                writer.writeheader()
            writer.writerows(log)
        print(f"increment {state['increments']} done: {updates_here} updates in {(time.time() - started) / 60:.1f} min, "
              f"{astray} rollouts astray, {skipped} skipped; validation {valid}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
