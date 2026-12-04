#!/bin/bash
# Add tendency_std (the size of a step's change, the scale of the network's output) to native/normalisation.pt, on
# the normalisation's own years (python -m Experiment.native tendency). A refit (native_refit.slurm) includes it.
#SBATCH --job-name=om2-tendency
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/tendency_%j.log
set -euo pipefail
export SLURM_CPUS_PER_TASK=16
mkdir -p /tmp/om2-emulator
ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
# HDF5 file locks on /software (NFS) can hang every reader (seen 2026-12-04); the data is read-only.
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /software/projects/pawsey0364/txs156/OM2-emulator/src; python -u -m Experiment.native tendency"
