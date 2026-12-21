#!/bin/bash
# One long-lived ssh session to the Pi 2 that prints a status line every 10 s (temperature, throttle flag,
# load, MemAvailable, Dirty and Writeback from /proc/meminfo, and any new kernel messages). Because the
# connection stays open, it keeps reporting even if the SD card stalls and sshd stops accepting new
# connections. Thermal rule: kills the stream client at >= 75 C or any throttle flag.
exec ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 mousej '
last=$(dmesg | wc -l)
while :; do
  t=$(vcgencmd measure_temp | tr -dc 0-9.); th=$(vcgencmd get_throttled | cut -d= -f2)
  m=$(awk "/^MemAvailable|^Dirty|^Writeback:/{printf \"%s=%s \", \$1, \$2}" /proc/meminfo)
  echo "$(date +%T) temp=$t thr=$th load=$(cut -d" " -f1 /proc/loadavg) $m"
  n=$(dmesg | wc -l); [ "$n" -gt "$last" ] && dmesg | tail -n $((n-last)) | sed "s/^/  KERN /"; last=$n
  if awk "BEGIN{exit !($t >= 75)}" || [ "$th" != "0x0" ]; then echo "$(date +%T) THERMAL EVENT, killing client"; pkill -f sonar-edge-run; fi
  sleep 10
done'
