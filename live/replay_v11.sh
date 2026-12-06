#!/usr/bin/env bash
# Runs live/replay_v11.py from a checkout of tag live-v1.1 until every hour in [start, end) has a forecast,
# restarting after a hang or a network failure.
# Usage: live/replay_v11.sh <checkout of live-v1.1> 2026-01-01T00 2026-04-01T00 <out dir>
set -u
here=$(cd "$(dirname "$0")/.." && pwd); code=$(cd "$1" && pwd); start=$2; end=$3; out=$(mkdir -p "$4" && cd "$4" && pwd)
for attempt in $(seq 1 200); do
  (cd "$code" && PYTHONUNBUFFERED=1 "$here/.pixi/envs/nn/bin/python" "$here/live/replay_v11.py" \
     --start "$start" --end "$end" --out "$out") >> "$out/replay.log" 2>&1 && exit 0
  echo "attempt $attempt ended with $?; restarting in 60 s" >> "$out/replay.log"
  sleep 60
done
exit 1
