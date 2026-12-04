#!/bin/bash
# Run every 15 minutes (scrontab, see the end): pull every rerun year Gadi has finished, then submit the pipeline step
# (native_pipeline.slurm) if there is anything to ingest and no pipeline job is queued or running.
#
# Gadi writes outputNNN/COMPLETE last, when a year is collated: first line "year YYYY", then md5sum lines of the
# year's files (paths relative to outputNNN). The year is pulled from gadi-dm with rsync (Setonix's key is in Gadi's
# authorized_keys), checked against those md5s, and marked rerun/YYYY/.pulled.
#
# scrontab -e:
#   #SCRON --account=pawsey0364 --partition=copy --time=04:00:00 --job-name=om2-native-watch
#   */15 * * * * /software/projects/pawsey0364/txs156/OM2-emulator/jobs/native_watch.sh >> /scratch/pawsey0364/txs156/OM2-emulator/native/logs/watch.log 2>&1
set -uo pipefail
GADI=txs156@gadi-dm.nci.org.au
ARCHIVE=/scratch/v46/txs156/access-om2/archive/1deg_jra55_iaf_omip2_cycle6_rerun
RERUN=/scratch/pawsey0364/txs156/OM2-emulator/rerun
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
REPO=/software/projects/pawsey0364/txs156/OM2-emulator
mkdir -p "$RERUN" "$NATIVE/logs"
# One watcher at a time. (A flock on /scratch is not seen across nodes: two watchers pulled the same years at once.)
OTHERS=$(squeue -u "$USER" -h -t RUNNING -o "%i %j" | awk -v me="${SLURM_JOB_ID:-none}" '($2 ~ /^om2-native-(watch|pull)/) && $1 != me' | wc -l)
[ "$OTHERS" -gt 0 ] && exit 0

pull_year() {   # folder year
    local folder=$1 year=$2
    echo "$(date): pulling $year from $folder"
    mkdir -p "$RERUN/$year"
    if rsync -a --partial "$GADI:$folder/" "$RERUN/$year/" && (cd "$RERUN/$year" && tail -n +2 COMPLETE | md5sum -c --quiet); then
        touch "$RERUN/$year/.pulled"
        echo "$(date): $year pulled and checked"
    else
        echo "$(date): $year pull or md5 check failed; retried next time"
    fi
}
# Up to 4 years at once (one rsync stream reads ~100-300 MB/s).
ssh -o BatchMode=yes $GADI "for f in $ARCHIVE/output*/COMPLETE; do [ -f \$f ] && echo \$(dirname \$f) \$(head -1 \$f); done" 2>/dev/null > "$NATIVE/logs/complete.txt"
while read -r folder _ year; do
    [ -f "$RERUN/$year/.pulled" ] && continue
    while [ "$(jobs -rp | wc -l)" -ge 4 ]; do wait -n; done
    pull_year "$folder" "$year" &
done < "$NATIVE/logs/complete.txt"
wait

if ! squeue -u "$USER" -h -n om2-native | grep -q .; then
    PENDING=$(cd "$REPO/src" && python3.11 -c "
from pathlib import Path
rerun, native = Path('$RERUN'), Path('$NATIVE')
pulled = {int(p.parent.name) for p in rerun.glob('*/.pulled')}
# as native.pending_years: a year is ingested once the next year has been pulled (its last state is stamped there;
# 2018, the rerun's last year, at once: native.LAST_RERUN_YEAR)
ready = sum(1 for y in pulled if not (native / f'year_{y}.pt').exists() and (y + 1 in pulled or y == 2018))
print(ready)")
    if [ "${PENDING:-0}" -gt 0 ]; then
        sbatch "$REPO/jobs/native_pipeline.slurm" && echo "$(date): pipeline submitted for $PENDING year(s)"
    fi
fi
