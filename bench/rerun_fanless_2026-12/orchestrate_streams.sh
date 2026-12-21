#!/bin/bash
# Waits for each board's bench (rerun.py) to finish, then runs its stream plans through mouseb.
cd "$(dirname "$0")"
LOG=stream_orchestrate.log
done_on() { timeout 30 ssh -o BatchMode=yes "$1" 'grep -E "ALL DONE|STOP" ~/rerun_fanless/rerun.log' 2>/dev/null; }
for spec in pi4:testpi4@192.168.1.111 pi2:mousej; do
  b=${spec%%:*}; h=${spec#*:}
  until s=$(done_on $h) && [ -n "$s" ]; do sleep 120; done
  echo "$(date +%T) $b bench finished: $s" >> $LOG
  case "$s" in *STOP*) echo "$(date +%T) $b stopped on thermal rule; no streams" >> $LOG; continue;; esac
  # thermal guard: stop the client at >= 75 C or any throttle flag; a second event stops the board's plans
  rm -f guard_$b.events
  ( while [ ! -f guard_$b.stop ]; do
      r=$(timeout 20 ssh -o BatchMode=yes $h 'command vcgencmd measure_temp; command vcgencmd get_throttled' 2>/dev/null | tr '\n' ' ')
      t=$(echo "$r" | grep -o "temp=[0-9.]*" | cut -d= -f2); th=$(echo "$r" | grep -o "throttled=0x[0-9a-f]*" | cut -d= -f2)
      if [ -n "$t" ] && { awk "BEGIN{exit !($t >= 75)}" || [ "$th" != "0x0" ]; }; then
        echo "$(date +%T) $b THERMAL EVENT temp=$t throttled=$th" | tee -a guard_$b.events >> $LOG
        timeout 20 ssh -o BatchMode=yes $h 'command pkill -f sonar-edge-run' ; sleep 60
      fi
      sleep 10
    done ) &
  G=$!
  for plan in correct sweep long; do
    if [ -f guard_$b.events ] && [ $(wc -l < guard_$b.events) -ge 2 ]; then echo "$(date +%T) $b STOP: second thermal event" >> $LOG; break; fi
    if [ $b = pi2 ] && [ $plan = long ]; then export LONG_WORKERS=3; else export LONG_WORKERS=1; fi
    echo "$(date +%T) $b $plan start" >> $LOG
    python3 stream_m15.py $b $plan >> $LOG 2>&1
    echo "$(date +%T) $b $plan exit $?" >> $LOG
  done
  touch guard_$b.stop; wait $G; rm -f guard_$b.stop
done
echo "$(date +%T) ALL STREAMS DONE" >> $LOG
