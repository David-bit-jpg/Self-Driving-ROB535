#!/bin/bash
# bash run_irkd.sh exp:seed ...   irkd.py jobs one after another
cd "$(dirname "$0")/.."; mkdir -p logs
PY=${PY:-python}; export TMR_MEM=${TMR_MEM:-0.18}; DATA=${DATA:-data/MFNet}
for job in "$@"; do
  e=${job%:*}; s=${job#*:}
  [ -f runs_uda/${e}_s$s/result.json ] && continue
  echo "$(date '+%m-%d %H:%M') start $e seed $s"; "$PY" -u src/irkd.py --data $DATA --exp $e --seed $s > logs/${e}_s$s.log 2>&1
  echo "$(date '+%m-%d %H:%M') end $e $s exit $?"
done
echo done
