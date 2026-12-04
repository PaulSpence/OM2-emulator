#!/bin/bash
# The native emulator's pipeline step, submitted by native_watch.sh whenever a rerun year has been pulled:
#   ingest up to 8 pulled years not yet ingested, one per GCD (Experiment.native ingest), and fit the normalisation
#   once 1970-74 are in. Training is a separate job (native_pool_train.slurm).
# The rerun's 1.5-h output: /scratch/pawsey0364/txs156/OM2-emulator/rerun/YYYY; the ingested years, normalisation,
# checkpoint and logs: /scratch/pawsey0364/txs156/OM2-emulator/native.
#SBATCH --job-name=om2-native
#SBATCH --account=pawsey0364
#SBATCH --partition=highmem
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=960G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/pipeline_%j.log
# On a CPU highmem node (1 TB, 128 cores), charged to the CPU allocation: ingest is decompression, and its bulk
# formulae are cheap on CPU. A GPU node cost 8x as much per hour and ran out of memory with 8 years at once.
set -euo pipefail
REPO=/software/projects/pawsey0364/txs156/OM2-emulator
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
# The weather cache, read straight from /scratch (ingest reads each month's records once, in order).
mkdir -p /tmp/om2-emulator
ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
# HDF5 file locks on /software (NFS) can hang every reader (seen 2026-12-04); the data is read-only.
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
RUN="source $VENV/bin/activate; cd $REPO/src"

# Jobs submitted from the watcher inherit its SLURM_MEM_PER_CPU, which srun refuses alongside --mem.
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
echo "$(date): ingest"
# Up to 8 pending years at once, 16 decompression workers each (~60 GB a year with its workers' buffers).
srun -N 1 -n 8 -c 16 bash -c "$RUN; python -u -m Experiment.native ingest"
# Training is its own job now (jobs/native_pool_train.slurm), not part of this pipeline.

# More pulled years waiting (catching up)? Then the next pipeline step, one year each, until none are left.
REMAINING=$(python3.11 -c "
from pathlib import Path
rerun, native = Path('/scratch/pawsey0364/txs156/OM2-emulator/rerun'), Path('/scratch/pawsey0364/txs156/OM2-emulator/native')
pulled = {int(p.parent.name) for p in rerun.glob('*/.pulled')}
print(sum(1 for y in pulled if not (native / f'year_{y}.pt').exists() and (y + 1 in pulled or y == 2018)))")
if [ "${REMAINING:-0}" -gt 0 ]; then
    sbatch "$REPO/jobs/native_pipeline.slurm" && echo "$(date): next pipeline step submitted ($REMAINING year(s) waiting)"
fi
echo "$(date): done"
