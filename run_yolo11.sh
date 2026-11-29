#!/usr/bin/env bash
# YOLO11n reference detector, same protocol as YOLOv8n (yolo_run.py): pretrained 60 epochs and
# scratch 150 epochs, seeds 0 1 2, five scene folds. Starts after the M11 chains on this server.
cd ~/Projeler/oguz/sonar_edge
for t in a2 b2 c5 c6 e f; do until [ -f runs/m11/$t.done ]; do sleep 60; done; done
echo "M11 done, starting YOLO11n at $(date +%H:%M)"
export OMP_NUM_THREADS=4
.venv-yolo/bin/python src/sonar_edge/baselines/yolo_run.py --model yolo11n --prefix yolo11 --init pretrained --epochs 60 > runs/yolo11_pretrained.log 2>&1 &
.venv-yolo/bin/python src/sonar_edge/baselines/yolo_run.py --model yolo11n --prefix yolo11 --init scratch --epochs 150 > runs/yolo11_scratch.log 2>&1 &
wait
touch runs/yolo11.done
echo "YOLO11n done at $(date +%H:%M)"
