#!/bin/bash
# M14 on the Raspberry Pi 2: build ncnn 20261020 natively, then time each int8 model standalone.
#   setsid nohup bash run_pi2.sh > run_pi2.log 2>&1 < /dev/null &
# Thermal rule: before each run wait below 50 C; a run whose temperature reached 75 C or that set a
# throttle flag is repeated once after cooling below 55 C; if it happens again, the script stops.
set -u
D=~/ncnn_m14
CM=~/ncnnenv/bin/cmake
cd $D
if [ ! -f build/src/libncnn.a ]; then
  mkdir -p build && cd build
  $CM ../src -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF -DNCNN_OPENMP=ON -DNCNN_BUILD_TOOLS=OFF \
      -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_PYTHON=OFF \
      -DNCNN_SHARED_LIB=OFF -DCMAKE_C_FLAGS="-mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard" \
      -DCMAKE_CXX_FLAGS="-mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard" > ../cmake.log 2>&1 || { echo "cmake failed"; exit 1; }
  echo "build start $(date +%T)"
  nice make -j2 > ../make.log 2>&1 || { echo "make failed"; tail -20 ../make.log; exit 1; }
  echo "build done $(date +%T)"
  cd $D
fi
g++ -O2 -mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard -fopenmp -Isrc/src -Ibuild/src ncnn_mem.cpp \
    build/src/libncnn.a -o ncnn_mem -lpthread || { echo "link failed"; exit 1; }

temp() { vcgencmd measure_temp | sed "s/temp=//; s/'C//"; }
cool() { while [ "$(echo "$(temp) >= $1" | bc)" = 1 ]; do sleep 10; done; }

N=~/sonar_edge_pi2/ncnn_bench
MODELS="dets:$N/dets_int8:240:360:1 yolopico:$HOME/pico/yolopico_int8:256:384:3 nanodet:$N/nanodet_int8kl:256:384:3
        yolov8n:$N/yolov8n_int8:256:384:3 ssdlite:$N/ssdlite_int8:256:384:3 yolo11n:$HOME/y11/yolo11n_int8:256:384:3"
: > results.jsonl
for spec in $MODELS; do
  IFS=: read -r name path w h c <<< "$spec"
  for t in 1 4; do
    for attempt in 1 2; do
      cool 50
      vcgencmd get_throttled > /dev/null
      ( while true; do temp; sleep 2; done ) > temps.txt & S=$!
      out=$(./ncnn_mem $path.ncnn.param $path.ncnn.bin $w $h $c $t)
      kill $S
      maxt=$(sort -n temps.txt | tail -1); thr=$(vcgencmd get_throttled | cut -d= -f2)
      if [ "$(echo "$maxt < 75" | bc)" = 1 ] && [ "$thr" = "0x0" ]; then
        echo "{\"name\": \"$name\", \"attempt\": $attempt, \"max_temp_c\": $maxt, \"throttled\": \"$thr\", \"run\": $out}" >> results.jsonl
        echo "$(date +%T) $name t$t ok max ${maxt}C: $out"
        break
      fi
      echo "$(date +%T) $name t$t thermal event (max ${maxt}C, throttled $thr), attempt $attempt"
      [ $attempt = 2 ] && { echo "STOP: thermal event twice"; exit 1; }
      cool 55
    done
  done
done
echo "ALL DONE $(date +%T)"
