#!/usr/bin/env bash
# GPU が空いている（ほかの計算も研究の実験も無い）状態が 2 分続いたら measure.py を回す。
# 途中で研究の実験などが始まったら 5 秒以内に止め、空くのを待って続きから。全段が済んだら終わる。
set -u
ROOT="$HOME/personal/gpu-kaibou"
PY="$HOME/personal/gpu-portfolio/.venv/bin/python"
# sm120-ci は待っているあいだ GPU を使わず、ほかの GPU のプロセスがあれば自分から止まる作りなので、
# プロセスの名前では見ない（GPU を実際に使っているときだけ nvidia-smi で「使用中」になる）。
GUARD='vla-bench|vla-exp|exp[0-9]+_runner|bench\.py|digest'
LOG="$ROOT/data/bench/run.log"
mkdir -p "$ROOT/data/bench"
STEPS=(occ chase tlb stride size inflight add softmax mm_cfg mm_sq stages waves attn)

busy() {  # 0 = 使用中
  local me="$1"
  local mine; mine=$( { echo $$; [ -n "$me" ] && pgrep -P "$me"; [ -n "$me" ] && echo "$me"; } | sort -u)
  local g; g=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -v -x -F -f <(echo "$mine"; echo 0) | grep -c .)
  local r; r=$(pgrep -f -- "$GUARD" | grep -v -x -F -f <(echo "$mine"; echo 0) | grep -c .)
  local now; now=$(date +%H:%M)
  [[ "$now" > "06:20" && "$now" < "12:00" ]] && return 0
  [ $((g + r)) -gt 0 ]
}

left() { local n=0; for s in "${STEPS[@]}"; do [ -f "$ROOT/data/bench/$s.json" ] || n=$((n + 1)); done; echo $n; }

while [ "$(left)" -gt 0 ]; do
  free=0
  while [ $free -lt 24 ]; do  # 5 秒 × 24 = 2 分
    if busy ""; then free=0; else free=$((free + 1)); fi
    sleep 5
  done
  echo "$(date '+%F %T') start ($(left) left)" >> "$LOG"
  ( cd "$ROOT" && exec nice -n 5 "$PY" -I tools/measure.py "${STEPS[@]}" ) >> "$LOG" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 5
    if busy $pid; then
      echo "$(date '+%F %T') 研究などが始まったので止める" >> "$LOG"
      kill $pid; sleep 3; kill -9 $pid 2>/dev/null
      break
    fi
  done
  wait $pid 2>/dev/null
  echo "$(date '+%F %T') stop ($(left) left)" >> "$LOG"
done
echo "$(date '+%F %T') all done" >> "$LOG"
