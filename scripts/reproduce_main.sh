#!/bin/bash
# bash scripts/reproduce_main.sh [seeds]     the runs behind the main table, in dependency order (default seeds "0 1 2").
# PY = python with torch/torchvision/pycocotools/opencv; DATA = MFNet root; TMR_MEM = share of GPU memory per run.
cd "$(dirname "$0")/.."; mkdir -p logs
PY=${PY:-python}; export TMR_MEM=${TMR_MEM:-0.18}; DATA=${DATA:-data/MFNet}
job() {  # job FILE EXP SEED
  [ -f runs_uda/${2}_s$3/result.json ] && return
  echo "$(date '+%m-%d %H:%M') start $2 seed $3"
  "$PY" -u src/$1.py --data $DATA --exp $2 --seed $3 > logs/${2}_s$3.log 2>&1 || { echo "failed: $2 seed $3"; exit 1; }
}
job uda oracle 0                                   # reference: night labels (1 seed)
for s in ${1:-0 1 2}; do
  job uda   src_rgb         $s                     # baseline: day RGB only
  job uda   src_relight     $s                     # day RGB relit to night colours (teacher for st_single)
  job ens   st_single       $s                     # RGB teacher pseudo labels, score >= .5
  job ens   st_single_plain $s                     # same labels, student not relit (best without night IR)
  job irkd  ir_teacher      $s                     # IR-only Mask R-CNN on day IR
done
for s in ${1:-0 1 2}; do
  job irkd  st_irlabel      $s                     # main method: IR teacher (seed 0) labels night IR, score >= 0.5 -> RGB student
  job irkd  st_irlabel_t85  $s                     # check: score >= 0.85 (label-free rule)
  job irkd  st_irlabel_band $s                     # check: score >= 0.85 + ignore band
done
# extensions (SUMMARY Sec. 6); teachers first, seed 0 only
job irkd ir_teacher_r2 0
job irkd fuse_teacher 0
for s in 0 1 2; do
  for e in st_irlabel_band05 st_irlabel_r2 st_irlabel_w st_fuselabel; do job irkd $e $s; done
done
"$PY" analysis/uda_report.py $DATA
