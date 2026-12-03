#!/bin/bash
# M13 on the Jetson Nano, unattended (docs/M13-jetson-plan.md). Start from ~/sonar_edge_jetson:
#   setsid nohup bench/run_all.sh > logs/run_all.out 2>&1 < /dev/null &
# Stage A (clocks locked by jetson_clocks): C runtime, ncnn/ORT, TensorRT timings, fp16 outputs.
# Stage B (default clocks, MAXN): idle power, 5-min paced runs at 15 frames/s, two 30-min runs.
# A file `stopflag` in ~/sonar_edge_jetson ends the run after the current step.
set -u
cd ~/sonar_edge_jetson
PY=.venv/bin/python
step() { [ -f stopflag ] && { echo "stopflag: end $(date +%T)"; exit 0; }; echo "== $(date +%T) $*"; }

sudo -n nvpmodel -m 0
sudo -n jetson_clocks --store /home/hogib/sonar_edge_jetson/logs/clocks_default.conf 2>/dev/null || true
rm -f results/energy.json
mkdir -p logs results

if [ ! -f results/stage_a.done ]; then
  sudo -n jetson_clocks
  sudo -n jetson_clocks --show > logs/clocks_locked.txt
  step "C runtime";           (cd bench && python3 bench_c.py)
  step "ncnn / ORT on CPU";   (cd bench && ../$PY bench_cpu.py)
  step "TensorRT timings";    (cd bench && python3 bench_trt.py)
  step "fp16 check outputs";  (cd bench && python3 fp16_check.py run)
  sudo -n jetson_clocks --restore /home/hogib/sonar_edge_jetson/logs/clocks_default.conf
  touch results/stage_a.done
fi

sudo -n jetson_clocks --show > logs/clocks_default.txt
E="bench/energy.py"
step "idle";                  python3 $E idle --seconds 300 --tag idle_a
for m in small_360_cv_f0 small_wide_360_cv_f0; do
  step "C $m";                $PY $E c $m --seconds 300 --tag c_${m}
done
for m in dets detw yolopico nanodet yolov8n ssdlite yolo11n; do
  step "TRT fp16 $m";         python3 $E trt trt/${m}_fp16.engine --seconds 300 --tag trt_${m}_fp16
done
P=pi4; Y=3x384x256
for spec in "yolopico $P/pico/yolopico_int8.ncnn.param" "nanodet $P/sonar_edge_cv/ort/nanodet_int8kl.ncnn.param" \
            "yolov8n $P/sonar_edge_cv/ort/yolov8n_int8.ncnn.param" "ssdlite $P/sonar_edge_cv/ort/ssdlite_int8.ncnn.param" \
            "yolo11n $P/y11/yolo11n_int8.ncnn.param"; do
  set -- $spec
  step "ncnn int8 4 threads $1"; $PY $E ncnn $2 $Y --threads 4 --seconds 300 --tag ncnn4_$1
done
step "idle";                  python3 $E idle --seconds 300 --tag idle_b
step "30 min C Det-S";        $PY $E c small_360_cv_f0 --seconds 1800 --tag long_c_dets
step "30 min TRT YOLOv8n";    python3 $E trt trt/yolov8n_fp16.engine --seconds 1800 --tag long_trt_yolov8n
step "done"
touch results/all.done
