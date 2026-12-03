#!/bin/bash
# M13 follow-up, after run_all.sh: SSDLite on TensorRT with HardSwish rewritten (hardswish_rewrite.py).
# Same protocol: locked clocks for timing and fp16 outputs, default clocks for the 5-min energy run.
set -u
cd ~/sonar_edge_jetson
until [ -f results/all.done ] || [ -f stopflag ]; do sleep 60; done
[ -f stopflag ] && exit 0
echo "== $(date +%T) SSDLite TensorRT timings"
sudo -n jetson_clocks
(cd bench && python3 bench_trt.py ssdlite)
echo "== $(date +%T) SSDLite fp16 check outputs"
(cd bench && python3 fp16_check.py run ssdlite)
sudo -n jetson_clocks --restore /home/hogib/sonar_edge_jetson/logs/clocks_default.conf
echo "== $(date +%T) SSDLite energy"
python3 bench/energy.py trt trt/ssdlite_fp16.engine --seconds 300 --tag trt_ssdlite_fp16
echo "== $(date +%T) extra done"
touch results/extra.done
