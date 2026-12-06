"""Train the live graph network for the lower 48 (E63's live attention arm), to average with live/model_usa's XGBoost.

E63 (docs/experiments.md) found live attention + live XGBoost 3.1% above live XGBoost on 2023 (every seed). This trains
that network the way ml/train_live_usa.py trains the XGBoost: E57b's settings, 6 epochs, seeds 0-2, without the four
outage inputs (own inputs dropped, the neighbour grid's outage channels blanked), on actual weather.

  heldout  trained on 2020-2024 and scored on every 2025 decision with the five-run mean, averaged with the live
           XGBoost's held-out 2025 chances (data/cache/live_usa/pred_2025.parquet): the score against live XGBoost
           and warnings + outlook, and the alert level at the top 0.75% of 2025 county-hours. 2025 was scored once
           by E57b; this is a second look, reported as one
  final    trained on 2020-2025: the networks the live job runs, exported to live/model_usa_gnn/ (ONNX, the input
           transform as sklearn + JSON, the graph, the grid scaling) so live/usa_gnn.py needs neither torch nor ml/

Usage: pixi run -e nn python -m ml.train_live_gnn heldout|final
Writes ml/results/live_usa_gnn_2025.csv, data/cache/live_usa_gnn/, live/model_usa_gnn/.
"""
import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score as ap

from live.features import OUTAGE_INPUTS
from ml import data
from ml import forecast_test as ft
from ml import gnn_counties as g
from ml import usa_final_test as uf
from ml.uncertainty import day_weights, interval, pr_auc_resamples, storm_day

KIND, EPOCHS, SEEDS = "attention", 6, [0, 1, 2]
HELD_OUT, FINAL, TEST_YEAR = [2020, 2021, 2022, 2023, 2024], [2020, 2021, 2022, 2023, 2024, 2025], 2025
SHARE = ft.EQUAL_SHARE
NAME = "network (live)"
CACHE = data.ROOT / "data" / "cache" / "live_usa_gnn"
XGB_PRED = data.ROOT / "data" / "cache" / "live_usa" / "pred_2025.parquet"
MODEL = Path(__file__).resolve().parents[1] / "live" / "model_usa_gnn"
XGB_META = Path(__file__).resolve().parents[1] / "live" / "model_usa" / "meta.json"
RESULT = g.RESULTS / "live_usa_gnn_2025.csv"


def fit(years, extra=0):
    graph, grid, scale, cols, prep, rows, base = g.setup(years, extra=extra, drop=OUTAGE_INPUTS)
    assert not any(c in cols for c in OUTAGE_INPUTS)
    nets = {}
    for s in SEEDS:
        t0 = time.time()
        net, _ = g.train(KIND, rows, prep.sizes, base, grid, scale, graph, s, EPOCHS, hp={"epochs": EPOCHS})
        net.eval()
        nets[(NAME, s)] = net
        print(f"seed {s}: {EPOCHS} epochs on {years[0]}-{years[-1]} ({time.time() - t0:.0f}s)", flush=True)
    del rows
    return graph, grid, scale, cols, prep, nets


def heldout():
    CACHE.mkdir(parents=True, exist_ok=True)
    graph, grid, scale, cols, prep, nets = fit(HELD_OUT)
    for (_, s), net in nets.items():
        torch.save(net.state_dict(), CACHE / f"heldout_seed{s}.pt")
    del grid
    torch.cuda.empty_cache()
    grid = g.device_grid(g.build_grid(graph), scale, graph, TEST_YEAR, TEST_YEAR,
                         blank=[c for c in OUTAGE_INPUTS if c in g.GRID])
    pred = g.score_year(TEST_YEAR, cols, prep, nets, grid, scale, graph)     # five-run mean, as the XGBoost
    xgb = pd.read_parquet(XGB_PRED, columns=["region_fips", "block_start", "held_out"])
    official = pd.read_parquet(uf.DECISIONS, columns=["region_fips", "block_start", "p_official"])
    official["region_fips"] = official.region_fips.astype(str)
    xgb["region_fips"] = xgb.region_fips.astype(str)
    xgb = xgb.merge(official, on=["region_fips", "block_start"], how="inner", validate="1:1")
    pred["region_fips"] = pred.region_fips.astype(str)
    n = len(pred)
    pred = pred.merge(xgb[["region_fips", "block_start", "held_out", "p_official"]], on=["region_fips", "block_start"],
                      how="inner", validate="1:1")
    print(f"2025: {len(pred):,} of {n:,} decisions also scored by the live XGBoost ({len(xgb):,})", flush=True)
    seeds = [f"{NAME}|seed{s}" for s in SEEDS]
    pred["network"] = pred[seeds].mean(axis=1)
    pred["average"] = (pred.network + pred.held_out) / 2
    pred.to_parquet(CACHE / "pred_2025.parquet", index=False)

    y = pred.y.to_numpy().astype(int)
    first = storm_day(pd.Series([pd.Timestamp(f"{TEST_YEAR - 1}-12-31")]))[0]
    day = (storm_day(pred.block_start) - first).dt.days.to_numpy()
    counts, _ = day_weights(np.arange(day.max() + 1))
    p = {"warnings + outlook": pred.p_official, "live XGBoost": pred.held_out, "live network": pred.network,
         "live network + XGBoost": pred.average}
    p = {k: v.to_numpy() for k, v in p.items()}
    boot = {k: pr_auc_resamples(y, v, day, counts) for k, v in p.items()}
    rows = []
    for k, v in p.items():
        r = {"model": k, "pr_auc": ap(y, v)}
        r["pr_auc_lo"], r["pr_auc_hi"] = interval(boot[k])
        if k != "warnings + outlook":
            r["ratio_vs_official"] = r["pr_auc"] / ap(y, p["warnings + outlook"])
            r["ratio_lo"], r["ratio_hi"] = interval(boot[k] / boot["warnings + outlook"])
        if k not in ("warnings + outlook", "live XGBoost"):
            r["vs_xgb_gain"] = r["pr_auc"] / ap(y, p["live XGBoost"]) - 1
            r["vs_xgb_lo"], r["vs_xgb_hi"] = interval(boot[k] / boot["live XGBoost"] - 1)
        top = np.argpartition(-v, int(SHARE * len(y)))[:int(SHARE * len(y))]
        r["precision_at_share"], r["recall_at_share"] = y[top].mean(), y[top].sum() / y.sum()
        rows.append(r)
    for s, c in zip(SEEDS, seeds, strict=True):           # each seed's network averaged with the XGBoost
        rows.append({"model": f"live network seed {s} + XGBoost",
                     "pr_auc": ap(y, (pred[c].to_numpy() + p["live XGBoost"]) / 2)})
    out = pd.DataFrame(rows)
    out["alert_level"] = float(np.quantile(pred.average, 1 - SHARE))
    out["n_decisions"], out["n_outages"] = len(y), int(y.sum())
    out.to_csv(RESULT, index=False)
    print(out.round(4).to_string(index=False), flush=True)


def export(nets, graph, scale, prep, cols, d_nb):
    """The networks as ONNX and their inputs' transforms as plain files, for live/usa_gnn.py."""
    MODEL.mkdir(parents=True, exist_ok=True)
    k = graph.nbr.shape[1]
    for (_, s), net in nets.items():
        net = net.float().cpu().eval()
        ex = (torch.zeros(2, prep.sizes["n_num"]), torch.zeros(2, 5, dtype=torch.int64), torch.zeros(2, k, d_nb),
              torch.ones(2, k, dtype=torch.bool))
        torch.onnx.export(net, ex, MODEL / f"net_seed{s}.onnx", input_names=["num", "cats", "nb", "mask"],
                          output_names=["logit"], dynamic_axes={n: {0: "rows"} for n in ("num", "cats", "nb", "mask")},
                          opset_version=17, dynamo=False)
    joblib.dump(prep.qt, MODEL / "quantiles.joblib")
    (MODEL / "prep.json").write_text(json.dumps({"numeric": prep.numeric, "flags": [int(i) for i in prep.flags],
                                                 "county": prep.county, "state": prep.state}))
    np.savez(MODEL / "graph.npz", regions=np.array(graph.regions), nbr=graph.nbr, edge=graph.edge)
    (MODEL / "grid.json").write_text(json.dumps({
        "grid": g.GRID, "log": sorted(g.LOG), "mean": scale.mean.tolist(), "std": scale.std.tolist(),
        "blank": [c for c in OUTAGE_INPUTS if c in g.GRID]}))


def final():
    held = pd.read_csv(RESULT)
    graph, grid, scale, cols, prep, nets = fit(FINAL)
    for (_, s), net in nets.items():
        torch.save(net.state_dict(), CACHE / f"final_seed{s}.pt")
    export(nets, graph, scale, prep, cols, grid.d_nb)
    xgb_meta = json.loads(XGB_META.read_text())
    meta = {
        "trained": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "recipe": "docs/experiments.md E63: E57b's attention network without the four outage inputs, averaged with "
                  "live/model_usa's XGBoost",
        "kind": KIND, "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in g.DEFAULTS.items()},
        "epochs": EPOCHS, "seeds": SEEDS, "train_years": FINAL, "dropped_outage_inputs": OUTAGE_INPUTS,
        "inputs": cols, "xgboost": {"model": "live/model_usa", "trained": xgb_meta["trained"]},
        "lead_hours": xgb_meta["lead_hours"], "threshold_pct": xgb_meta["threshold_pct"],
        "run_ages": xgb_meta["run_ages"], "alert_share": SHARE,
        "alert_level": float(held.alert_level.iloc[0]),
        "alert_level_choice": "held out: the networks trained on 2020-2024 averaged with the XGBoost trained on "
                              "2020-2024, their top 0.75% of 2025 county-hours",
        "held_out_2025": held.dropna(subset=["pr_auc_lo"]).set_index("model").pr_auc.round(4).to_dict(),
    }
    (MODEL / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"exported to {MODEL}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["heldout", "final"])
    a = p.parse_args()
    print(f"device {g.DEVICE}; root {data.ROOT}", flush=True)
    heldout() if a.stage == "heldout" else final()


if __name__ == "__main__":
    main()
