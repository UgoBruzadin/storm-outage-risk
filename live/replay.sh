#!/usr/bin/env bash
# Runs live/replay.py until every hour in [start, end) has a forecast, restarting after a hang or a network failure.
# Usage: live/replay.sh 2026-01-01T00 2026-02-01T00 <out dir>
set -u
start=$1; end=$2; out=$3
mkdir -p "$out"
for attempt in $(seq 1 200); do
  pixi run -e nn python -m live.replay --start "$start" --end "$end" --out "$out" --hang 60 >> "$out/replay.log" 2>&1 && exit 0
  echo "attempt $attempt ended with $?; restarting in 60 s" >> "$out/replay.log"
  sleep 60
done
exit 1
