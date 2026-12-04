#!/bin/bash
# bash run_jobs.sh exp:seed ...     runs the listed jobs one after another, 18% of GPU memory each
cd "$(dirname "$0")/.."; mkdir -p logs
PY=${PY:-python}; export TMR_MEM=${TMR_MEM:-0.18}; DATA=${DATA:-data/MFNet}
for job in "$@"; do
  e=${job%:*}; s=${job#*:}
  [ -f runs_uda/${e}_s$s/result.json ] && continue
  echo "$(date '+%m-%d %H:%M') start $e seed $s"
  "$PY" -u src/uda.py --data $DATA --exp $e --seed $s > logs/${e}_s$s.log 2>&1
  echo "$(date '+%m-%d %H:%M') end $e seed $s exit $?"
done
echo done
