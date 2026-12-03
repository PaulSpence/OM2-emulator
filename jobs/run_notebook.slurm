#!/bin/bash
# Run a notebook from notebooks/ headless on whole Setonix GPU nodes (Pawsey): 8 MI250X GCDs each, data-parallel
# training. The Slurm counterpart of run_notebook.pbs (Gadi). One node by default. sbatch -N 2 runs on 16 GCDs (same
# results) but measured no faster: CRPS stage 2 took 3.5 min an epoch on 2 nodes against 2.7 on 1 (1 Dec 2026).
#
#   sbatch --export=ALL,NOTEBOOK=Ocean_Emulator_UNet,SEED=42,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.slurm
#   sbatch -J om2-crps43 --export=ALL,NOTEBOOK=Ocean_Emulator_UNet_CRPS,SEED=43,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.slurm
#
# srun starts the notebook once per GCD (one Slurm task each). Every copy runs the same cells on its own GCD
# (cell 2 picks it from the task number) and Lightning trains them as one data-parallel run; after training the
# other copies stop, and copy 0 alone runs the tests. Copy 0's executed notebook, with all outputs, and this log
# go to runs/.
#
# The notebook is taken from git at NOTEBOOK_COMMIT (default: HEAD when the job starts), so editing or saving the
# working copy cannot change a queued run.
#
# gpu-highmem (490 GB a node, against 245 GB on gpu): each copy holds the fields cache in host memory, and all
# share the page cache of the memory-mapped caches.
#
# The large caches live on /scratch (purged after 21 days untouched); the copies that last are in Acacia (rclone
# remote "acacia0364", bucket taimoor, emulator_cache/). This job restores any the purge took, touches them so they
# are kept, and copies them to the node's own NVMe disk (/tmp): the data folder's emulator_cache/ links to those
# node-local copies. Memory-mapped from /scratch, every copy of the notebook faulted them in at ~100 MB/s (the
# weather cache alone took 17 minutes per job). The caches (bytes):
#   coupler_weather_all_v1.pt  the 3-hourly JRA55-do weather (both UNet notebooks, the daily notebook)
#   daily_fields_v5.pt, daily_coupler_v4.pt  the daily notebook's data and coupler inputs
#SBATCH --job-name=om2-notebook
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-highmem
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=1-00:00:00
#SBATCH --output=/software/projects/pawsey0364/txs156/OM2-emulator/runs/%x_%j.log

set -euo pipefail

REPO=/software/projects/pawsey0364/txs156/OM2-emulator
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
CACHE=/scratch/pawsey0364/txs156/OM2-emulator/cache
CACHES="coupler_weather_all_v1.pt:102126679702 daily_fields_v5.pt:56734205387 daily_coupler_v4.pt:20398751232"

module load rclone/1.68.1
START=$(date +%s)
for entry in $CACHES; do
    FILE=${entry%%:*}
    BYTES=${entry##*:}
    if [ "$(stat -c %s "$CACHE/$FILE" 2>/dev/null || echo 0)" != "$BYTES" ]; then
        echo "$FILE missing or incomplete on scratch: restoring from Acacia"
        mkdir -p "$CACHE"
        rclone copy "acacia0364:taimoor/emulator_cache/$FILE" "$CACHE"/
    fi
    touch "$CACHE/$FILE"

    # To every node's NVMe, in 16 parallel 64 MiB-block streams per node (one stream reads /scratch at ~260 MB/s).
    BLOCKS=$(( (BYTES + 67108863) / 67108864 ))
    PER=$(( (BLOCKS + 15) / 16 ))
    srun -N "$SLURM_NNODES" --ntasks-per-node=1 -c 16 bash -c "
        mkdir -p /tmp/om2-emulator
        LOCAL=/tmp/om2-emulator/$FILE
        if [ \"\$(stat -c %s \$LOCAL 2>/dev/null || echo 0)\" != $BYTES ]; then
            for i in \$(seq 0 15); do
                dd if=$CACHE/$FILE of=\$LOCAL bs=64M skip=\$((i * $PER)) seek=\$((i * $PER)) count=$PER conv=notrunc,sparse status=none &
            done
            wait
        fi
        [ \$(stat -c %s \$LOCAL) = $BYTES ] || { echo \"Staging $FILE failed on \$(hostname)\"; exit 1; }
    "
done
echo "Caches on the NVMe of all $SLURM_NNODES nodes in $(( $(date +%s) - START )) s"

cd "$REPO"
mkdir -p runs
COMMIT=${NOTEBOOK_COMMIT:-$(git rev-parse HEAD)}
NOTEBOOK=${NOTEBOOK:-Ocean_Emulator_UNet}
export SEED=${SEED:-42}
NAME=${NOTEBOOK}_seed${SEED}_${SLURM_JOB_ID}
INPUT=runs/${NAME}.ipynb
# NOTEBOOK_FILE: run that file instead (an uncommitted test copy, e.g. with fewer epochs).
if [ -n "${NOTEBOOK_FILE:-}" ]; then
    cp "$NOTEBOOK_FILE" "$INPUT"
    COMMIT="(file $NOTEBOOK_FILE)"
else
    git show "${COMMIT}:notebooks/${NOTEBOOK}.ipynb" > "$INPUT"
fi
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); ${NOTEBOOK} seed ${SEED} from commit ${COMMIT}"

# torch.compile's caches on each node's /tmp, one per job (not in $HOME: 1 GB quota). A cache shared on /scratch
# stalled a run when two jobs started at once (ranks stuck before an early collective); recompiling costs each job
# about 2-3 minutes in its first epoch.
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
# The notebooks set PYTORCH_CUDA_ALLOC_CONF; this is the same setting under its device-generic name, which ROCm
# builds read (checked on an MI250X).
export PYTORCH_ALLOC_CONF=expandable_segments:True

# AMD's convolution library (MIOpen) and its compiler. With benchmark=True MIOpen compiled and timed every
# candidate kernel of every convolution (~40 kernels/s, about an hour before the first steps finished). FAST: pick
# kernels from MIOpen's tuned database and heuristics instead. Its databases and the compiled kernels live on the
# node's /tmp during the job (8 processes writing them at once; /scratch's locking is not made for that), seeded
# from and saved back to /scratch, so each job reuses what the earlier ones compiled.
export MIOPEN_FIND_MODE=FAST
KERNEL_CACHE=/scratch/pawsey0364/txs156/.miopen_cache
export MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
mkdir -p "$KERNEL_CACHE"
srun -N "$SLURM_NNODES" --ntasks-per-node=1 bash -c "mkdir -p /tmp/miopen/db /tmp/miopen/cache /tmp/miopen/comgr
                                                    cp -r $KERNEL_CACHE/. /tmp/miopen/ 2>/dev/null || true"
trap 'rsync -a /tmp/miopen/ "$KERNEL_CACHE"/ || true' EXIT

module load pytorch/2.13.0-rocm7.2.4
# Inside the container, with the venv (lightning, xarray, netCDF4, ...); the kernel is the venv's "om2-emulator"
# kernelspec (the default python3 kernel would run the container's python, without them). Every task sees all 8
# GCDs of its node and uses the one its task number on the node names. Copies other than 0 end their kernel after
# training on purpose (os._exit), which nbconvert reports as an error: only copy 0's exit status counts. The kernels talk to nbconvert over
# Unix sockets in a folder of their own (ipc): 8 kernels on a node picking random TCP ports at once collided.
srun -N "$SLURM_NNODES" -n "$SLURM_NTASKS" -c 8 --gres=gpu:8 bash -c "
    source $VENV/bin/activate
    export JUPYTER_PATH=$VENV/share/jupyter
    export JUPYTER_RUNTIME_DIR=/tmp/jupyter_\${SLURM_JOB_ID}_\$SLURM_PROCID
    mkdir -p \$JUPYTER_RUNTIME_DIR
    if [ \$SLURM_PROCID = 0 ]; then
        rocm-smi --showproductname 2>/dev/null | grep -m1 'Card series' || true
        OUTPUT='${NAME}_executed'
    else
        OUTPUT=${NAME}_copy\$SLURM_PROCID
    fi
    python -m jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=om2-emulator \
        --KernelManager.transport=ipc --KernelManager.ip=\$JUPYTER_RUNTIME_DIR/kernel \
        --output-dir runs --output \"\$OUTPUT\" \
        '$INPUT' > runs/${NAME}_copy\$SLURM_PROCID.out 2>&1 \
    || [ \$SLURM_PROCID != 0 ]
"
rm -f runs/${NAME}_copy[1-9]*.ipynb runs/${NAME}_copy[1-9]*.out

echo "Finished at $(date)"
