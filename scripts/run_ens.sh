#!/bin/bash
# bash run_ens.sh exp:seed ...   ens.py jobs one after another (exp:P = make the shared pseudo labels only)
cd "$(dirname "$0")/.."; mkdir -p logs
PY=${PY:-python}; export TMR_MEM=${TMR_MEM:-0.18}; DATA=${DATA:-data/MFNet}
for job in "$@"; do
  e=${job%:*}; s=${job#*:}
  if [ "$s" = P ]; then
    [ -f runs_uda/pseudo_$e/pseudo_info.json ] && continue
    echo "$(date '+%m-%d %H:%M') pseudo $e"; "$PY" -u src/ens.py --data $DATA --exp $e --pseudo_only > logs/pseudo_$e.log 2>&1
  else
    [ -f runs_uda/${e}_s$s/result.json ] && continue
    echo "$(date '+%m-%d %H:%M') start $e seed $s"; "$PY" -u src/ens.py --data $DATA --exp $e --seed $s > logs/${e}_s$s.log 2>&1
  fi
  echo "$(date '+%m-%d %H:%M') end $e $s exit $?"
done
echo done
