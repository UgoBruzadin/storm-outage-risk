"""Everything the graph-network tuning reads, in one folder, so it can run without the warehouse (E61, on Keck).

  graph.npz           the counties, their links (padded) and edge inputs, as gnn_counties.Graph builds them
  grid.npy            the hour x county x GRID array (float16, NaN = missing) for FIRST..LAST only
  train_rows.parquet  ft.train_rows for FIRST..TRAIN_LAST (sampled, weighted), the rows E57b trained on
  bundle.json         the years, the grid's first hour, and the GRID inputs

gnn_counties reads the bundle instead of the warehouse when STORM_GNN_BUNDLE points at this folder.

Usage: STORM_ROOT=<main checkout> pixi run -e nn python -m ml.gnn_bundle <out folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml import forecast_test as ft
from ml import gnn_counties as g

FIRST, TRAIN_LAST, LAST = 2020, 2023, 2024


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    graph = g.Graph()
    np.savez(out / "graph.npz", regions=np.array(graph.regions), nbr=graph.nbr, edge=graph.edge)

    raw = g.build_grid(graph)
    a = g.hour_index(pd.Timestamp(f"{FIRST}-01-01"))
    b = min(len(raw), g.hour_index(pd.Timestamp(f"{LAST + 1}-01-01")))
    grid = np.lib.format.open_memmap(out / "grid.npy", mode="w+", dtype=np.float16, shape=(b - a, *raw.shape[1:]))
    for i in range(a, b, 2000):
        grid[i - a:min(i + 2000, b) - a] = raw[i:min(i + 2000, b)]
    grid.flush()
    print(f"grid: hours {a:,}-{b:,} of {len(raw):,}", flush=True)

    rows = ft.train_rows(list(range(FIRST, TRAIN_LAST + 1)))
    rows.to_parquet(out / "train_rows.parquet", index=False, row_group_size=500_000)
    print(f"training rows: {len(rows):,}, {int(rows.y.sum()):,} outages", flush=True)

    (out / "bundle.json").write_text(json.dumps({
        "first": FIRST, "train_last": TRAIN_LAST, "last": LAST, "grid_start": f"{FIRST}-01-01", "grid": g.GRID}))


if __name__ == "__main__":
    main(sys.argv[1])
