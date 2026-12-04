#!/bin/bash
# bash scripts/smoke_test.sh      runs the main pipeline end to end on tiny fake data (CPU, ~5 min). Scores are meaningless; it checks the code runs.
cd "$(dirname "$0")/.."; set -e
T=${TMPDIR:-/tmp}/tmr_smoke; rm -rf "$T"; export CUDA_VISIBLE_DEVICES=
${PY:-python} tools/make_fake.py "$T/fake" > /dev/null
for j in "uda src_rgb" "irkd ir_teacher" "irkd st_irlabel"; do set -- $j
  ${PY:-python} src/$1.py --data "$T/fake" --exp $2 --epochs 1 --out "$T/runs" > "$T/$2.log" 2>&1; echo "ok: $2"; done
${PY:-python} src/evaluate.py --data "$T/fake" --ckpt "$T/runs/st_irlabel_s0/model.pth" --check
