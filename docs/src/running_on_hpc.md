# Running on HPC

The notebooks run unchanged on three kinds of GPU. What differs between machines is the job script, the software
environment and where the data lives.

| Machine | GPU | Memory per GPU | Job script | GPUs per job |
|---|---|---|---|---|
| Setonix (Pawsey) | AMD MI250X (one GCD) | 64 GB | `jobs/run_notebook.slurm` | 8 per node (data parallel) |
| Gadi (NCI) `gpuhopper` | NVIDIA H200 | 141 GB | `jobs/run_notebook.pbs` | 1 |
| Gadi (NCI) `gpuvolta` | NVIDIA V100 | 32 GB | `jobs/run_notebook.pbs` (change the queue) | 1 |

All three train with 16-bit mixed precision (`precision="16-mixed"`); the bulk formulae, the budget constraint and
the flux-form columns always run in 32 or 64 bit.

## How a notebook uses the GPUs

Cell 2 of every notebook reads its place in the job from Slurm's environment:

```python
RANK = int(os.environ.get("SLURM_PROCID", 0))                # this copy, 0 .. WORLD_SIZE - 1
WORLD_SIZE = int(os.environ.get("SLURM_STEP_NUM_TASKS", 1))  # copies, one per GPU
LOCAL_RANK = int(os.environ.get("SLURM_LOCALID", 0))         # this copy's GPU on its node
```

On Setonix the job script starts **one copy of the notebook per GPU** (`srun`), and Lightning trains them as one
data-parallel run: each GPU takes an equal share of every batch and the gradients are averaged. After training,
the other copies exit and copy 0 runs the tests. Outside Slurm (Gadi, or an interactive session) the variables are
absent, so the notebook runs as a single copy on the first GPU, with the whole batch on it.

Batches are counted over all GPUs, so the results do not depend on the number of GPUs, only the memory per GPU
does (see [V100](#gadi-v100-gpuvolta) below).

## Setonix: AMD MI250X

**Software.** The PyTorch ROCm module plus a virtual environment with the rest:

```bash
module load pytorch/2.13.0-rocm7.2.4
source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate
```

The venv carries Lightning, xarray, netCDF4 and a Jupyter kernelspec named `om2-emulator`; notebooks must run on
that kernel (the container's default `python3` kernel has no Lightning).

**Submit.**

```bash
sbatch --export=ALL,NOTEBOOK=Ocean_Emulator_Daily,SEED=42,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.slurm
# a test copy that is not committed:
sbatch -p gpu-dev -t 03:00:00 --export=ALL,NOTEBOOK=Ocean_Emulator_Daily,NOTEBOOK_FILE=/path/to/copy.ipynb jobs/run_notebook.slurm
```

The job takes the notebook from git at `NOTEBOOK_COMMIT` (default: `HEAD` when the job starts), so editing the
working copy cannot change a queued run. It uses one whole `gpu-highmem` node (8 GCDs, 490 GB): each copy holds its
data in host memory and all share the page cache of the memory-mapped caches. A second node (`sbatch -N 2`) gives
the same results but measured no faster.

What the job script does before starting the notebooks:

1. **Caches to the node's NVMe.** The large caches (the 102 GB weather, the 57 GB daily fields, the 20 GB daily
   coupler inputs) live on `/scratch`, which is purged after 21 days untouched. The job restores any that are
   missing from Acacia (`acacia0364:taimoor/emulator_cache/`), touches them, and copies them to `/tmp` in 16
   parallel streams (~2 minutes). The notebooks read them through links in the data folder's `emulator_cache/`.
   Memory-mapped straight from `/scratch`, every copy of the notebook faulted them in at ~100 MB/s.
2. **Compile caches per job.** `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` go to `/tmp`, one per job: a cache
   shared on `/scratch` stalled two jobs that started at once.
3. **MIOpen.** `MIOPEN_FIND_MODE=FAST`: with cuDNN-style benchmarking MIOpen compiled and timed every candidate
   convolution kernel (about an hour before the first step). Its kernel databases are seeded from and saved back to
   `/scratch/.../.miopen_cache`, so each job reuses what earlier ones compiled.
4. **Jupyter over Unix sockets.** Eight kernels on one node picking random TCP ports at once collided; each copy
   talks to its kernel over IPC in a folder of its own.

**Short tests.** `gpu-dev` has idle nodes most of the time and a 4-hour limit: run a copy of the notebook with fewer
epochs and shorter tests there (`NOTEBOOK_FILE=`) before a full run.

**Memory per GCD (64 GB).** The monthly notebooks keep the weather in host memory and copy each batch's months to
the GPU; the daily notebook always does. A month of daily training steps for 4 samples peaks at ~6 GB.

## Gadi: NVIDIA H200 (`gpuhopper`)

The notebooks were first developed here.

**Software.** No venv: the PyEarthTools module and a user site-packages:

```bash
module purge          # ~/.bashrc loads conda/analysis3, cuda and openmpi/4.1.7, which clash with pet
module use /g/data/dk92/apps/Modules/modulefiles
module load pet/2025.05
export PYTHONUSERBASE=/g/data/v46/txs156/python-userbase
```

**Submit.**

```bash
qsub -v NOTEBOOK=Ocean_Emulator_UNet_CRPS,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.pbs
qsub -N om2-daily -l walltime=24:00:00 -v NOTEBOOK=Ocean_Emulator_Daily,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.pbs
```

`run_notebook.pbs` asks for one H200 with 12 CPUs and 95 GB of memory (`ngpus=1, ncpus=12, mem=97280M`), 100 GB of
job-local disk and the `/g/data` projects the inputs live in (`-l storage=...`). With 141 GB on the GPU, the monthly
notebooks put the whole weather cache on the GPU when it fits with 40 GB to spare.

**Data paths.** The Settings cells point at Setonix (`/software/projects/pawsey0364/...`). On Gadi set `DATA_PATH`,
`GRID_PATH`, `RESTORE_TARGET_PATH` (and for the daily notebook `DATA_DIR`, and `DAILY_DIR` in `src/Experiment/daily.py` and its
copy in the notebook's data cell) to the Gadi copies under
`/g/data/nm47/txs156/OM2-emulator/data/`, and `REPO` to your clone. The coupler's raw inputs (JRA55-do in `qv56`,
ACCESS-OM2 output in `ik11`) are read directly on Gadi when a cache has to be built.

**One GPU, the whole batch.** A single copy holds every sample of a batch. The batch sizes in the Settings cells are
totals, so nothing needs changing on an H200.

## Gadi: NVIDIA V100 (`gpuvolta`)

The same as the H200, on the `gpuvolta` queue:

```bash
qsub -q gpuvolta -l ngpus=1,ncpus=12,mem=95GB \
     -v NOTEBOOK=Ocean_Emulator_UNet,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.pbs
```

`gpuvolta` gives 12 CPUs per GPU, as `gpuhopper` does.

**Memory (32 GB).** The weather cache stays in host memory (it is used on the GPU only when it fits with 40 GB to
spare). With one GPU holding the whole batch:

- **Monthly notebooks**: fit as set (the 12 scored months of a CRPS batch peaked at ~23 GB).
- **Daily notebook**: the default batches (32 samples in stage 1; 8 samples × 4 members in stage 2) need well over
  32 GB on one GPU. Lower `STAGE1_BATCH` and `STAGE2_BATCH` (e.g. to 4 and 1); this changes the training, so expect
  different results from a Setonix run.

`torch.compile` made a V100 training step ~2.5× faster; the first step of every new batch size compiles for about a
minute.

## Daily data on Gadi

The daily notebook reads ACCESS-OM2's daily output (`cycle6_daily/`, 1970–2018, ~55 files) and builds its caches
from it. That folder lives on Setonix and in Acacia (`acacia0364:taimoor/cycle6_daily`); on Gadi rebuild it with the
extraction scripts kept next to it (`make_cycle6_daily.py`, `make_cycle6_ice_vel.py`) or copy it from Acacia, then
point `DAILY_DIR` at it.
