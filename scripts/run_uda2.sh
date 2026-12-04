#!/bin/bash
# bash run_uda2.sh A|B     two lanes run side by side, each capped at 18% of GPU memory (40% allowed in total).
# Lane order respects dependencies (a student needs its stage-1 run of the same seed, in the same lane).
cd "$(dirname "$0")/.."; mkdir -p logs
PY=${PY:-python}; export TMR_MEM=${TMR_MEM:-0.18}; DATA=${DATA:-data/MFNet}
A="st_full:0 st_full:1 st_full:2"
B="st_full_nocheck:2 src_full_noprior:0"
[ "$1" = A ] && L=$A || L=$B
for job in $L; do
  e=${job%:*}; s=${job#*:}
  [ -f runs_uda/${e}_s$s/result.json ] && continue
  echo "$(date '+%m-%d %H:%M') start $e seed $s"
  "$PY" -u src/uda.py --data $DATA --exp $e --seed $s > logs/${e}_s$s.log 2>&1
  echo "$(date '+%m-%d %H:%M') end $e seed $s exit $?"
done
echo lane $1 done
