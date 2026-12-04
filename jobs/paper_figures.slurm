#!/bin/bash
# Every paper figure and numbers.csv (paper/figures.py) from a free-run ensemble (jobs/native_freerun.slurm), on a CPU
# node. ACCESS-OM2 reduced the same way (native_freerun accessom2) once per span, shared by every run:
#   sbatch jobs/paper_figures.slurm OUT FIRST_YEAR LAST_YEAR          (figures in OUT/figures)
# (-p long when highmem's queue is long: its nodes have 245 GB.)
#SBATCH --job-name=om2-figures
#SBATCH --account=pawsey0364
#SBATCH --partition=highmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=230G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/figures_%j.log
set -euo pipefail
export SLURM_CPUS_PER_TASK=$SLURM_TRES_PER_TASK; export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK#cpu=}   # not the submitting shell's
OUT=$1 FIRST=$2 LAST=$3
REPO=/software/projects/pawsey0364/txs156/OM2-emulator
SHARED=/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/accessom2_${FIRST}_${LAST}
# The grid reads the weather cache through a link to /tmp/om2-emulator, where the GPU jobs stage it: link it here.
srun bash -c "mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/"
# HDF5 file locks on /software (NFS) can hang every reader (seen 2026-12-04); the data is read-only.
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
# python is the container's only inside srun
PY="source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd $REPO/src; python -u"
[ -f $SHARED/accessom2.pt ] || srun bash -c "$PY -m Experiment.native_freerun accessom2 $SHARED $FIRST $LAST"
# No members in OUT (yet): ACCESS-OM2's reduction only, ahead of the free runs.
ls "$OUT"/member_*.pt >/dev/null 2>&1 || { echo "$(date): no members in $OUT: ACCESS-OM2 reduced only"; exit 0; }
ln -sf $SHARED/accessom2.pt "$OUT/accessom2.pt"
srun bash -c "$PY $REPO/paper/figures.py $OUT $OUT/figures"
echo "$(date): done"
