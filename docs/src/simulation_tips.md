# Simulation tips

Lessons that cost a run to learn.

## Data and storage

- **Keep data on non-purgeable storage.** `/scratch` on Setonix is purged after 21 days untouched; caches there are
  backed up to Acacia and restored by the job script. Anything that cannot be rebuilt cheaply belongs on
  `/software` or in Acacia.
- **Read caches from the node's NVMe, not from Lustre.** Memory-mapped from `/scratch`, eight processes faulting in
  random days ran at ~100 MB/s and a daily epoch did not finish in 25 minutes; from `/tmp` it takes about a minute.
- **The monthly file's time axis starts in 1958-01**; the emulators start in 1970 (offset 144 months).
- **SST is in K** in both the monthly and daily data, whatever the `units` attribute says.

## Normalisation

- **Watch the largest |z| of ACCESS-OM2's own data.** A std that collapses somewhere (under sea ice) turns ordinary
  anomalies into hundreds of stds, which then dominate the loss. Check the max and the 99.99th percentile of the
  training data's |z| per variable before training.
- **One scale per flux** for the forcing, for the same reason.

## Training

- **Start daily networks from persistence** and lengthen rollouts gradually: an untrained network diverges within
  a month of daily steps.
- **Count the curriculum in updates, not epochs.** A daily epoch of one draw per month is ~11 updates; the first
  daily run moved to 5-day rollouts after 33 and blew up. Draw each month several times per epoch.
- **Nothing the emulator's surface feeds back on should be stiffer than the step.** CICE's quadratic ice drag on the
  emulator's current, with the ice prescribed, ran away within five days; the stress under the ice is prescribed.
- **Constant batch sizes** (`drop_last=True`): a smaller last batch makes `torch.compile` recompile mid-epoch, which
  broke recomputed (checkpointed) steps.
- **Do not nest `torch.utils.checkpoint`**: a nested recompute failed PyTorch's metadata check after a recompile.
- **Clear the autocast cache after no-gradient steps** (`torch.clear_autocast_cache()`): 16-bit weight copies made
  without gradients would cut the scored steps off from the weights.
- **Raise torch.compile's recompile limit** when several networks or batch sizes share a compiled module: past the
  default 8 it silently falls back to uncompiled code.
- **Lightning returns a trained module on the CPU**: move it back to the GPU before testing.
- **A NaN loss under mixed precision** silently skips the update; the notebooks stop instead.

## Coupling

- **No truth in the forcing.** Anything in the forcing that depends on ACCESS-OM2's surface of the step being
  predicted is a leak the network will exploit (it did, twice: the lagged flux remainder and the restoring
  difference). Build the remainder at the same-day/same-month surface and compute the restoring from the emulator's
  SSS alone.
- **Do not iterate the coupling** to remove the lag bias: it changes ACCESS-OM2's coupling sequence, and the emulator
  would no longer replace MOM in place.

## Data-parallel jobs

- **Make every stop collective.** A check that raises on one GPU only (a NaN loss) leaves the other copies waiting
  at the next gradient exchange until the job's walltime; the job script cannot see it, because only copy 0's exit
  status counts. The daily notebook sums the non-finite flag over all GPUs before raising.
- **Profile a running job with `py-spy dump --pid <kernel pid>`** (installed in the Setonix venv), through
  `srun --jobid=<job> --overlap`: seven copies stuck in the same optimizer step and one missing is a stopped copy.
