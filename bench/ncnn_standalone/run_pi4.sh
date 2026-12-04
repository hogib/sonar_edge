#!/bin/bash
# M14 on the Raspberry Pi 4: static aarch64 build of ncnn_mem.cpp (ncnn 20261020, default flags,
# cross-compiled on the laptop), int8 and fp32 files the paper's Pi 4 ncnn timings used.
#   setsid nohup bash run_pi4.sh > run_pi4.log 2>&1 < /dev/null &
# Thermal rule as run_pi2.sh: wait below 50 C before each run; a run reaching 75 C or setting a
# throttle flag is repeated once after cooling below 55 C; a second event stops the script.
set -u
cd ~/m14
temp() { vcgencmd measure_temp | sed "s/temp=//; s/'C//"; }
cool() { while [ "$(echo "$(temp) >= $1" | bc)" = 1 ]; do sleep 10; done; }
O=$HOME/sonar_edge_cv/ort
MODELS="dets:$HOME/c7/dets_c7_int8kl:240:360:1 yolopico:$HOME/pico/yolopico_int8:256:384:3
        nanodet:$O/nanodet_int8kl:256:384:3 yolov8n:$O/yolov8n_int8:256:384:3
        ssdlite:$O/ssdlite_int8:256:384:3 yolo11n:$HOME/y11/yolo11n_int8:256:384:3
        dets_fp32:$HOME/c7/dets_c7_fp32:240:360:1 yolopico_fp32:$HOME/pico/yolopico_fp32:256:384:3
        nanodet_fp32:$O/nanodet:256:384:3 yolov8n_fp32:$O/yolov8n:256:384:3
        ssdlite_fp32:$O/ssdlite:256:384:3 yolo11n_fp32:$HOME/y11/yolo11n_fp32:256:384:3"
: > results.jsonl
for spec in $MODELS; do
  IFS=: read -r name path w h c <<< "$spec"
  for t in 1 4; do
    for attempt in 1 2; do
      cool 50
      vcgencmd get_throttled > /dev/null
      ( while true; do temp; sleep 2; done ) > temps.txt & S=$!
      out=$(./ncnn_mem_a64 $path.ncnn.param $path.ncnn.bin $w $h $c $t)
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
