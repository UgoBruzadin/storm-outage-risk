"""Does live/usa_gnn.py's network give the chances the training code gives? (needs the warehouse and torch)

On the sampled 2025 rows of a few hours (the 4 with the most new outages and 2 quiet ones), each row's chance from
the exported networks two ways:
  training  ml/gnn_counties: nn_tabular.Prep, the warehouse grid on the GPU (DeviceGrid), the torch networks
  live      live/usa_gnn.Network: the JSON + sklearn transform, the grid rebuilt from that hour's rows of every county
            (mart_study__region_1h, the table the live inputs were checked against in live/parity_usa.py), ONNX
The live job's own inputs equal the warehouse's (live/parity_usa.py), so this closes the network's side.

Usage: pixi run -e nn python -m live.parity_usa_gnn
"""
import duckdb
import numpy as np
import pandas as pd
import torch

from live import usa_gnn
from ml import data
from ml import forecast_test as ft
from ml import gnn_counties as g
from ml import train_live_gnn as t


def main():
    net = usa_gnn.Network()
    rows = ft.train_rows([2025])
    rows["region_fips"] = rows.region_fips.astype(str)
    busy = rows[rows.y == 1].groupby("block_start").size().nlargest(4).index.tolist()
    quiet = rows.groupby("block_start").size().sample(2, random_state=0).index.tolist()
    hours = busy + quiet
    rows = rows[rows.block_start.isin(hours)].reset_index(drop=True)

    graph, grid, scale, cols, prep, train, base = g.setup(t.FINAL, extra=0, drop=t.OUTAGE_INPUTS)
    del train
    assert cols == net.meta["inputs"], "the exported inputs differ from the training code's"
    nets = []
    for s in t.SEEDS:
        m = g.GraphNet(t.KIND, d_nb=grid.d_nb, **prep.sizes).to(g.DEVICE)
        m.load_state_dict(torch.load(t.CACHE / f"final_seed{s}.pt", map_location=g.DEVICE))
        nets.append(m)
    r = g.Rows(rows, prep, graph)
    p_train = np.mean([g.predict(m, r, grid, scale, graph) for m in nets], axis=0)

    con = duckdb.connect(str(data.DB), read_only=True)
    cols_sql = ", ".join(f"{c}::DOUBLE AS {c}" for c in g.GRID)
    p_live = np.zeros(len(rows))
    for h in hours:
        allc = con.sql(f"SELECT region_fips, {cols_sql} FROM marts.mart_study__region_1h "
                       f"WHERE hour = TIMESTAMP '{h}'").df()
        here = (rows.block_start == h).to_numpy()
        p_live[here] = net.predict(rows[here].reset_index(drop=True), net.grid_values(allc))
    con.close()

    diff = np.abs(p_live - p_train)
    report = pd.DataFrame({"hour": rows.block_start, "y": rows.y, "train": p_train, "live": p_live, "diff": diff})
    by_hour = report.groupby("hour").agg(rows=("y", "size"), outages=("y", "sum"), max_diff=("diff", "max"),
                                         mean_chance=("train", "mean"))
    print(by_hour.to_string(), flush=True)
    print(f"{len(rows):,} rows: largest difference {diff.max():.2e}, "
          f"relative {np.max(diff / np.maximum(p_train, 1e-6)):.2e}", flush=True)
    assert diff.max() < 1e-4, "the live network's chances differ from the training code's"
    print("parity: the live network matches the training code", flush=True)


if __name__ == "__main__":
    main()
