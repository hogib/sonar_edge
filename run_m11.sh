#!/usr/bin/env bash
# M11 candidates C1-C4 and C7 (docs/M11-accuracy-plan.md), 5 scene folds x seeds 0 1 2 each, Det-S recipe.
# C0 (small_360_*cv), C5 (small_480_*cv) and C6 (small48_360_*cv) are separate runs. Two chains:
#   ./run_m11.sh a      # C1 (3 seeds), C3 (3 seeds), C7 seed 0
#   ./run_m11.sh b      # C2 (3 seeds), C4 (3 seeds), C7 seeds 1 2
# Selection afterwards, never before all runs exist: uv run python select_m11.py
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$(dirname "$0")"
teacher() { case $1 in 0) echo small_wide_360_cv ;; *) echo small_wide_360_s$1_cv ;; esac; }
cv() {  # cv NAME SEED [flags...]
  local name=$1 seed=$2; shift 2
  ./run_cv.sh "$name" small 4/3 150 strong "$seed" "$@"
}
c1() { cv m11_c1_ema_s$1_cv "$1" --ema; }
c2() { cv m11_c2_cp_s$1_cv "$1" --copy-paste --rfs; }
c3() { cv m11_c3_kd_s$1_cv "$1" --distill-teacher "$(teacher "$1")"; }
c4() { cv m11_c4_box_s$1_cv "$1" --box-loss ttf; }
c7() { cv m11_c7_all_s$1_cv "$1" --ema --copy-paste --rfs --distill-teacher "$(teacher "$1")" --box-loss ttf; }
mkdir -p runs/m11
case ${1:?chain a or b} in
  a) for s in 0 1 2; do c1 $s; done; for s in 0 1 2; do c3 $s; done; c7 0 ;;
  b) for s in 0 1 2; do c2 $s; done; for s in 0 1 2; do c4 $s; done; c7 1; c7 2 ;;
  *) echo "unknown chain $1" >&2; exit 2 ;;
esac
touch "runs/m11/$1.done"
