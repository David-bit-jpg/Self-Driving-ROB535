#!/bin/bash
# bash scripts/reproduce_figures.sh [MFNET_ROOT]    poster figures from the saved results in results/ (CPU, a few minutes, no training).
# Charts need only results/; the night-example figure also reads the MFNet images.
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES= ${PY:-python} analysis/poster_figs.py ${1:-${DATA:-data/MFNet}}
