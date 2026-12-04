#!/bin/bash
# Refit the native emulator's normalisation on its training years (CPU highmem; the CPU allocation).
#   sbatch jobs/native_refit.slurm 1970 1980
#SBATCH --job-name=om2-native-fit
#SBATCH --account=pawsey0364
#SBATCH --partition=highmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=900G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/refit_%j.log
set -euo pipefail
export SLURM_CPUS_PER_TASK=128
mkdir -p /tmp/om2-emulator
ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
# HDF5 file locks on /software (NFS) can hang every reader (seen 2026-12-04); the data is read-only.
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /software/projects/pawsey0364/txs156/OM2-emulator/src; python -u -m Experiment.native fit $1 $2"
