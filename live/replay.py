"""Replay the frozen lower-48 live job over past hours, from the public archives (the 2026 blind test, set B).

Runs live/usa_gnn.run for every decision hour in [--start, --end), one after another, which runs live/usa.run first
(the live-usa-v1 XGBoost: identical to that tag's code; the only change since is one line after its file is saved)
and then the graph network averaged in. Each hour writes, under --out:
  xgboost/predictions/YYYY/MM/DD/HH.parquet   live-usa-v1's forecast
  predictions/YYYY/MM/DD/HH.parquet           network + XGBoost's forecast
  inputs/YYYY/MM/DD/HH.parquet                every input row of the hour (for the warnings + outlook baseline)
  store.parquet                               the past hours carried between decisions, as the live job's cache

Three things differ from the live job, none of which changes a value:
  - each HRRR run is fetched once and kept for the five decisions that use it (the live job fetches it each hour)
  - host names are looked up once every 10 minutes (WSL's resolver hangs under many lookups; getaddrinfo has no
    timeout)
  - a watchdog ends the process if an hour takes over --hang minutes; run it in a loop (live/replay.sh), which
    starts again at the first hour without a forecast

Usage: pixi run -e nn python -m live.replay --start 2026-01-01T00 --end 2026-02-01T00 --out <dir>
"""
import argparse
import os
import socket
import threading
import time
from pathlib import Path

import pandas as pd

from live import usa, usa_gnn

_lookup, _cache = socket.getaddrinfo, {}


def cached_getaddrinfo(*args, **kwargs):
    key = (args, tuple(sorted(kwargs.items())))
    hit = _cache.get(key)
    if hit is None or time.time() - hit[0] > 600:
        hit = (time.time(), _lookup(*args, **kwargs))
        _cache[key] = hit
    return hit[1]


_original_forecasts, _runs = usa.forecasts, {}


def cached_forecasts(regions, runs):
    """usa.forecasts, each run fetched once (None kept too: a run missing now is missing for good in a replay)."""
    missing = [r for r in runs if r not in _runs]
    for r in missing:
        _runs[r] = _original_forecasts(regions, [r])
    for r in sorted(_runs)[:-12]:                                   # keep the dozen newest
        del _runs[r]
    found = [_runs[r] for r in runs if _runs[r] is not None]
    return pd.concat(found, ignore_index=True) if found else None


def watchdog(minutes):
    """Ends the process unless pet() is called every `minutes`."""
    last = [time.time()]

    def loop():
        while True:
            time.sleep(30)
            if time.time() - last[0] > minutes * 60:
                print(f"watchdog: no hour finished in {minutes} min, exiting", flush=True)
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()
    return lambda: last.__setitem__(0, time.time())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True, help="exclusive")
    p.add_argument("--out", required=True)
    p.add_argument("--hang", type=float, default=20, help="minutes an hour may take")
    a = p.parse_args()
    socket.getaddrinfo = cached_getaddrinfo
    usa.forecasts = cached_forecasts
    out = Path(a.out)
    pet = watchdog(a.hang)
    for hour in pd.date_range(a.start, a.end, freq="h", inclusive="left"):
        if (out / "predictions" / f"{hour:%Y/%m/%d/%H}.parquet").exists():
            continue
        t0 = time.time()
        try:
            _, rows = usa_gnn.run(hour, out, out / "store.parquet")
        except RuntimeError as e:
            if not str(e).startswith("no HRRR run"):                # a network failure: exit, the loop retries
                raise
            print(f"{hour:%Y-%m-%d %H}Z skipped: {e}", flush=True)
            (out / "skipped.txt").open("a").write(f"{hour:%Y-%m-%dT%H}\t{e}\n")
            pet()
            continue
        path = out / "inputs" / f"{hour:%Y/%m/%d/%H}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(path, index=False, compression="zstd")
        pet()
        print(f"  done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
