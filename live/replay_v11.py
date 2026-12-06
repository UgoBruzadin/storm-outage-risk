"""Replay the frozen Missouri + Illinois live job (tag live-v1.1) over past hours, from the public archives.

live-v1.1 reads the past hours of weather from Open-Meteo, which serves only hours counted back from now, so a past
hour can't be replayed unchanged. This runs the tag's own code (live.predict.run) with that one call replaced: the
past 12 hours come from the HRRR archive on AWS instead, each hour h from run h-1's first forecast hour, the source
Open-Meteo serves (checked to rounding on 60 counties x 8 hours of 2025: storm-outage-risk live/usa.py), converted
and rounded as live/usa.py's hourly() does. Everything else (warnings, outlooks, the forecast runs, the inputs, the
model) is the tag's code. Each archive hour is fetched once and kept for the 12 decisions that use it.

Run from a checkout of the tag, with its directory first on the path (live/replay_v11.sh does this):
  cd <checkout of live-v1.1>; python <this file> --start 2026-01-01T00 --end 2026-02-01T00 --out <dir>
Writes, under --out: predictions/YYYY/MM/DD/HH.parquet and inputs/YYYY/MM/DD/HH.csv.gz (the tag's own files).
"""
import argparse
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())                       # the tag's checkout, not this file's repository
from ingest import fetch_hrrr_forecast as fh          # noqa: E402
from live import features as lf                       # noqa: E402
from live import predict, sources                     # noqa: E402

PAST = 12                                             # sources.weather's past_hours
_lookup, _dns = socket.getaddrinfo, {}
_hours = {}


def cached_getaddrinfo(*args, **kwargs):
    key = (args, tuple(sorted(kwargs.items())))
    hit = _dns.get(key)
    if hit is None or time.time() - hit[0] > 600:
        hit = (time.time(), _lookup(*args, **kwargs))
        _dns[key] = hit
    return hit[1]


def first_hour(run, regions, pool, fhour=1):
    """Forecast hour `fhour` of one run at every region's point (live/usa.py fetch_first_hour); None if missing."""
    fips, trow, tcol, irow, icol = (regions[c].to_numpy() for c in ("region_fips", "tile_row", "tile_col", "row",
                                                                     "col"))
    tiles = sorted(set(zip(trow, tcol, strict=True)))
    stem = f"{fh.BASE}/{run:%Y%m%d}/{run:%Y%m%d_%H}z_fcst.zarr"
    jobs = {(name, t): f"{stem}/{path}/{path.split('/')[0]}/{path.split('/')[1]}/0.{t[0]}.{t[1]}"
            for name, path in fh.VARIABLES.items() for t in tiles}
    raw = dict(zip(jobs, pool.map(fh.get, jobs.values()), strict=True))
    if any(v is None for v in raw.values()):
        return None
    out = {"region_fips": fips, "hour": run + pd.Timedelta(hours=fhour)}
    for name in fh.VARIABLES:
        v = np.full(len(fips), np.nan, dtype="float32")
        for t in tiles:
            cube = np.frombuffer(fh.BLOSC.decode(raw[(name, t)]), dtype="<f4").reshape(-1, fh.TILE, fh.TILE)
            if len(cube) < fhour:
                return None
            here = (trow == t[0]) & (tcol == t[1])
            v[here] = cube[fhour - 1][irow[here], icol[here]]
        v[v == -9999.0] = np.nan
        out[name] = v
    return pd.DataFrame(out)


def hourly(s):
    """Archive values -> lf.hourly_weather's columns, rounded as Open-Meteo rounds (live/usa.py hourly, rain)."""
    s = s.astype({c: "float64" for c in fh.VARIABLES})
    mm = s.precip_mm.round(2)
    return pd.DataFrame({
        "region_fips": s.region_fips.astype(str), "hour": s.hour, "gust_ms": s.gust_ms.round(2),
        "wind10_ms": np.hypot(s.u10, s.v10).round(2), "wind850_ms": np.hypot(s.u850, s.v850).round(2),
        "cape_jkg": s.cape_jkg, "temp_c": (s.temp_k - 273.15).round(2), "freezing_level_m": s.freezing_level_m.round(1),
        "precip_mm": mm.where(mm <= 100), "shear_ms": np.hypot(s.u500 - s.u10, s.v500 - s.v10),
    })


def archive_weather(hour):
    """The past PAST hours as lf.hourly_weather would give them from Open-Meteo, from the archive."""
    regions = pd.read_parquet(lf.STATIC / "regions.parquet")
    parts = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for back in range(1, PAST + 1):
            h = hour - pd.Timedelta(hours=back)
            if h not in _hours:
                part = None
                for k in (1, 2, 3):          # a run missing from the archive: the next older runs, as live/usa.py
                    part = first_hour(h - pd.Timedelta(hours=k), regions, pool, fhour=k)
                    if part is not None:
                        break
                _hours[h] = None if part is None else hourly(part)
            if _hours[h] is not None:
                parts.append(_hours[h])
    for h in [h for h in _hours if h < hour - pd.Timedelta(hours=PAST + 1)]:
        del _hours[h]
    return pd.concat(parts, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True, help="exclusive")
    p.add_argument("--out", required=True)
    p.add_argument("--hang", type=float, default=20, help="minutes an hour may take")
    a = p.parse_args()
    socket.getaddrinfo = cached_getaddrinfo
    out = Path(a.out)
    last = [time.time()]

    def watch():
        while True:
            time.sleep(30)
            if time.time() - last[0] > a.hang * 60:
                print(f"watchdog: no hour finished in {a.hang} min, exiting", flush=True)
                os._exit(3)
    threading.Thread(target=watch, daemon=True).start()

    for hour in pd.date_range(a.start, a.end, freq="h", inclusive="left"):
        if (out / "predictions" / f"{hour:%Y/%m/%d/%H}.parquet").exists():
            continue
        hw = archive_weather(hour)
        sources.weather = lambda regions, past_hours=PAST, hw=hw: hw          # what predict.run asks for ...
        predict.lf.hourly_weather = lambda raw: raw                          # ... already in hourly form
        try:
            predict.run(hour, out, keep_inputs=True)
        except RuntimeError as e:
            if not str(e).startswith("no HRRR run"):
                raise
            print(f"{hour:%Y-%m-%d %H}Z skipped: {e}", flush=True)
            (out / "skipped.txt").open("a").write(f"{hour:%Y-%m-%dT%H}\t{e}\n")
        last[0] = time.time()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
