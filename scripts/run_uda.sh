#!/bin/bash
# bash run_uda.sh        all day -> night runs, one at a time (15% of the GPU fits one run).
# Seed 0: every experiment. Seeds 1 and 2: the five that make the main table.
cd "$(dirname "$0")/.."
mkdir -p logs
PY=${PY:-python}; export TMR_MEM=${TMR_MEM:-0.18}; DATA=${DATA:-data/MFNet}
ALL="src_rgb src_full st_rgb st_full st_full_nocheck src_full_noprior oracle src_paste src_sil"
MAIN="src_rgb src_full st_rgb st_full st_full_nocheck"
for job in $(for e in $ALL; do echo "$e:0"; done; for s in 1 2; do for e in $MAIN; do echo "$e:$s"; done; done); do
  e=${job%:*}; s=${job#*:}
  [ -f runs_uda/${e}_s$s/result.json ] && continue
  echo "$(date '+%m-%d %H:%M') start $e seed $s ($PY)"
  "$PY" -u src/uda.py --data $DATA --exp $e --seed $s > logs/${e}_s$s.log 2>&1
  echo "$(date '+%m-%d %H:%M') end $e seed $s exit $?"
done
echo all done
