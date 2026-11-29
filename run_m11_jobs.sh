#!/usr/bin/env bash
# Run an explicit list of M11 cross-validations (same definitions as run_m11.sh), for spreading
# the candidates over several machines:   ./run_m11_jobs.sh TAG c7:2 c4:2 c3:1 ...
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$(dirname "$0")"
teacher() { case $1 in 0) echo small_wide_360_cv ;; *) echo small_wide_360_s$1_cv ;; esac; }
cv() { local name=$1 seed=$2; shift 2; ./run_cv.sh "$name" small 4/3 150 strong "$seed" "$@"; }
tag=$1; shift
mkdir -p runs/m11
for job in "$@"; do
  c=${job%%:*}; s=${job##*:}
  case $c in
    c1) cv m11_c1_ema_s${s}_cv "$s" --ema ;;
    c2) cv m11_c2_cp_s${s}_cv "$s" --copy-paste --rfs ;;
    c3) cv m11_c3_kd_s${s}_cv "$s" --distill-teacher "$(teacher "$s")" ;;
    c4) cv m11_c4_box_s${s}_cv "$s" --box-loss ttf ;;
    c7) cv m11_c7_all_s${s}_cv "$s" --ema --copy-paste --rfs --distill-teacher "$(teacher "$s")" --box-loss ttf ;;
    *) echo "unknown job $job" >&2; exit 2 ;;
  esac
  echo "JOB DONE $job $(date +%H:%M)"
done
touch "runs/m11/$tag.done"
