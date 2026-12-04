#!/bin/bash
# bash run_all.sh MFNET_ROOT [seeds]    e.g. bash run_all.sh D:/ThermalMaskRCNN/MFNet "0 1 2"
cd "$(dirname "$0")/.."
for s in ${2:-0}; do for e in rgb teacher fitnets sil ours sil_gt; do
  ${PY:-python} src/run.py --data "$1" --exp $e --seed $s || exit 1
done; done
${PY:-python} analysis/report.py --data "$1"
