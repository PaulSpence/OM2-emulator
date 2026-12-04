#!/bin/bash
# A free-run ensemble of a trained native network (src/Experiment/native_freerun.py) on one Setonix node (8 GCDs x
# MEMBERS_PER_GPU members). The figures are CPU work, a job of their own after it (jobs/paper_figures.slurm):
#   J=$(sbatch --parsable jobs/native_freerun.slurm NETWORK OUT FIRST_YEAR LAST_YEAR)
#   sbatch --dependency=afterok:$J jobs/paper_figures.slurm OUT FIRST_YEAR LAST_YEAR
# Needs native/train_YYYY.pt for FIRST_YEAR-1 .. LAST_YEAR.
# ~0.4 s a simulated day: 25 years ~1 h (~512 SU an hour).
#SBATCH --job-name=om2-freerun
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-highmem
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/freerun_%j.log
set -euo pipefail
NETWORK=$1 OUT=$2 FIRST=$3 LAST=$4
REPO=/software/projects/pawsey0364/txs156/OM2-emulator
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
mkdir -p /tmp/om2-emulator
cp /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
# HDF5 file locks on /software (NFS) can hang every reader (seen 2026-12-04); the data is read-only.
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
export MASTER_ADDR=$(hostname)
echo "$(date): free runs $FIRST-$LAST of $NETWORK"
srun -N 1 -n 8 -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; cd $REPO/src; python -u -m Experiment.native_freerun run $NETWORK $OUT $FIRST $LAST"
echo "$(date): done"
