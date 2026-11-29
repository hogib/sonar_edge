#!/usr/bin/env bash
# M12 (docs/M12-review2-checks.md): grouping sensitivity (loose scene folds) and refined Det-W.
# Waits until the MCNN baselines on this machine have finished, then runs one chain per argument:
#   ./run_m12.sh ls   Det-S original recipe, loose folds, seeds 0 1 2
#   ./run_m12.sh lw   Det-W original recipe, loose folds, seeds 0 1 2
#   ./run_m12.sh rw   Det-W refined (no distillation), scene folds, seeds 0 1 2
#   ./run_m12.sh ly   YOLOv8n pretrained, loose folds, seeds 0 1 2 (needs .venv-yolo)
set -euo pipefail
cd "$(dirname "$0")"
export PATH=$HOME/.local/bin:$PATH OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
until [ -f ~/Projeler/oguz/sonar_cnn/logs/stream_a.done ] && [ -f ~/Projeler/oguz/sonar_cnn/logs/stream_b.done ]; do sleep 60; done
mkdir -p runs/m12
case $1 in
  ls) for s in 0 1 2; do SONAR_EDGE_SPLIT=splits/scene_folds_loose_v1.json ./run_cv.sh loose_small_360_s${s}_cv small 4/3 150 strong $s; done ;;
  lw) for s in 0 1 2; do SONAR_EDGE_SPLIT=splits/scene_folds_loose_v1.json ./run_cv.sh loose_small_wide_360_s${s}_cv small_wide 4/3 150 strong $s; done ;;
  rw) for s in 0 1 2; do ./run_cv.sh m12_detw_ref_s${s}_cv small_wide 4/3 150 strong $s --ema --copy-paste --rfs --box-loss ttf; done ;;
  ly) .venv-yolo/bin/python src/sonar_edge/baselines/yolo_run.py --init pretrained --epochs 60 --seeds 0 1 2 \
        --data-subdir yolo_loose --prefix loose_yolo --workers 1 ;;
esac
touch runs/m12/$1.done
