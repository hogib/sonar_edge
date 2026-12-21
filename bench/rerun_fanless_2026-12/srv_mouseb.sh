#!/bin/bash
# Stand-in for runtime/sonar-stream in run_stream.py: runs the stream server on mouseb (wired,
# 192.168.1.117) and copies its ack log back. Local paths are mapped to the staged copies in
# ~/sonar_edge_m15 on mouseb; the server's stderr (its log) comes back over ssh unchanged.
args=(); log=""
while [ $# -gt 0 ]; do
  case "$1" in
    --log) log="$2"; args+=(--log "/tmp/m15_stream/$(basename "$2")"); shift 2;;
    *.aris) args+=("sonar_edge_m15/data/raw/dans_aris/$(basename "$1")"); shift;;
    *) args+=("$1"); shift;;
  esac
done
ssh -o BatchMode=yes -o ServerAliveInterval=15 mouseb "mkdir -p /tmp/m15_stream && cd ~ && exec sonar_edge_m15/runtime/sonar-stream ${args[*]}"
rc=$?
[ -n "$log" ] && scp -q -o BatchMode=yes "mouseb:/tmp/m15_stream/$(basename "$log")" "$log"
exit $rc
