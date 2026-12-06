"""The graph network without outage data, with storm movement, and three-model averages, on 2023 (docs/experiments.md,
E63).

  net --arm i   one network arm (ARMS[i]) trained on 2020-2022 with E57b's settings for 6 epochs, seeds 0-2; its
                chances on 2023's sampled rows -> <OUT>/live/net_<arm>.parquet (Keck: STORM_GNN_BUNDLE)
  xgb           E55's XGBoost recipe, full and live (without the 4 outage inputs), trained on 2020-2022, seeds 0-2,
                scored on the same 2023 rows -> <OUT>/live/xgb.parquet (local: needs the warehouse)
  judge         the comparisons of the plan -> ml/results/gnn_live_2023.csv

Usage: pixi run -e nn python -m ml.gnn_live net --arm 0      (Keck: hpc/keck/e63_net.sbatch)
       STORM_XGB_DEVICE=cuda pixi run -e gpu python -m ml.gnn_live xgb
       pixi run -e nn python -m ml.gnn_live judge
"""
import argparse
import time

import numpy as np
import pandas as pd

from ml import gnn_counties as g

TRAIN, VAL, EPOCHS, SEEDS = [2020, 2021, 2022], 2023, 6, [0, 1, 2]
OUTAGE = ["pct_out_now", "max_pct_out_prev_24h", "near_pct_out_max", "up_pct_out_max"]   # live/features.OUTAGE_INPUTS
LAGS = (3, 6)
ARMS = {                                          # name: (layer kind, live, storm movement)
    "attention": ("attention", False, False),
    "attention live": ("attention", True, False),
    "attention live + movement": ("attention", True, True),
    "max-pool live": ("max-pool", True, False),
    "max-pool": ("max-pool", False, False),
}
FOLDER = g.OUT / "live"
KEYS = ["region_fips", "block_start"]


def val_rows():
    if g.BUNDLE is not None:
        return g.bundle_rows([VAL])
    from ml import forecast_test as ft
    return ft.train_rows([VAL])


def net(i):
    name = list(ARMS)[i]
    kind, live, movement = ARMS[name]
    graph, grid, scale, cols, prep, rows, base = g.setup(TRAIN, extra=1, drop=OUTAGE if live else (),
                                                         lags=LAGS if movement else ())
    assert not live or not any(c in cols for c in OUTAGE), "an outage input is still in"
    print(f"{name}: {len(cols)} own inputs, {getattr(grid, 'd_nb', None)} numbers per link", flush=True)
    df = val_rows()
    val = g.Rows(df, prep, graph)
    out = df[KEYS + ["y", "weight"]].copy()
    out["region_fips"] = out.region_fips.astype(str)
    hp = {"epochs": EPOCHS}
    for s in SEEDS:
        t0 = time.time()
        model, scores = g.train(kind, rows, prep.sizes, base, grid, scale, graph, s, EPOCHS, val=val, hp=hp,
                                label="2023")
        out[f"{name}|seed{s}"] = g.predict(model, val, grid, scale, graph)
        print(f"{name} seed {s}: {EPOCHS} epochs, 2023 PR-AUC by epoch {np.round(scores, 4).tolist()} "
              f"({time.time() - t0:.0f}s)", flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FOLDER / f"net_{name.replace(' ', '_').replace('+', 'plus')}.parquet", index=False)


def xgb():
    from ml import data, models
    from ml import usa_ablation as ua
    from ml import usa_final_test as uf
    from ml.moving_window import THRESHOLD_PCT
    size, kept, features, params = uf.recipe()
    live = [c for c in features if c not in OUTAGE]
    assert len(features) - len(live) == len(OUTAGE), "E55's inputs should hold all four outage inputs"
    print(f"E55 recipe: {size}; {len(features)} inputs, live {len(live)}", flush=True)
    df = data.sampled_years(THRESHOLD_PCT, TRAIN + [VAL], ua.LEAD, add=ua.add_train)
    df = df[df.win_gust_max_ms.notna()].reset_index(drop=True)
    df["region_fips"] = df.region_fips.astype(str)
    train, test = df[df.block_start.dt.year < VAL], df[df.block_start.dt.year == VAL].reset_index(drop=True)
    del df
    out = test[KEYS + ["y", "weight"]].copy()
    for tag, cols in (("XGBoost", features), ("XGBoost live", live)):
        for s in SEEDS:
            t0 = time.time()
            m = models.build("xgboost", params | {"random_state": s})
            m.fit(train[cols], train.y, sample_weight=train.weight)
            out[f"{tag}|seed{s}"] = m.predict_proba(test[cols])[:, 1]
            print(f"{tag} seed {s} ({time.time() - t0:.0f}s)", flush=True)
            FOLDER.mkdir(parents=True, exist_ok=True)
            out.to_parquet(FOLDER / "xgb.parquet", index=False)


# ---------- judging ----------

def weighted_ap(y, p, w):
    order = np.argsort(-p, kind="stable")
    y, p, w = y[order], p[order], w[order]
    last = np.r_[p[1:] != p[:-1], True]
    tp, fp = np.cumsum(w * y)[last], np.cumsum(w * (1 - y))[last]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    return float(np.sum(np.diff(np.r_[0, tp / tp[-1]]) * precision))


def resamples(y, p, w, codes, counts):
    """Weighted PR-AUC for each storm-day resample (row weight x the day's draw count), sorting once."""
    order = np.argsort(-p, kind="stable")
    y, p, w, codes = y[order], p[order], w[order], codes[order]
    last = np.r_[p[1:] != p[:-1], True]
    out = np.empty(len(counts))
    for i, c in enumerate(counts):
        ww = w * c[codes]
        tp, fp = np.cumsum(ww * y)[last], np.cumsum(ww * (1 - y))[last]
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        out[i] = np.sum(np.diff(np.r_[0, tp / tp[-1]]) * precision)
    return out


def judge():
    from ml.uncertainty import day_weights, interval, storm_day
    pred = pd.read_parquet(FOLDER / "xgb.parquet")
    n = len(pred)
    for f in sorted(FOLDER.glob("net_*.parquet")):
        net_df = pd.read_parquet(f).drop(columns=["y", "weight"])
        net_df["block_start"] = pd.to_datetime(net_df.block_start)
        pred = pred.merge(net_df, on=KEYS, how="inner", validate="1:1")
    print(f"2023 rows: {len(pred):,} scored by every arm (XGBoost had {n:,})", flush=True)
    y, w = pred.y.to_numpy().astype(float), pred.weight.to_numpy().astype(float)
    seed = {a: {s: pred[f"{a}|seed{s}"].to_numpy() for s in SEEDS}
            for a in dict.fromkeys(c.split("|")[0] for c in pred.columns if "|seed" in c)}

    def avg(*arms):
        return {s: np.mean([seed[a][s] for a in arms], axis=0) for s in SEEDS}

    for live, sfx in ((False, ""), (True, " live")):
        x = "XGBoost" + sfx
        for a in ("attention" + sfx, "max-pool" + sfx) + (("attention live + movement",) if live else ()):
            if a in seed:
                seed[f"{a} + XGBoost"] = avg(a, x)
        if "attention" + sfx in seed and "max-pool" + sfx in seed:
            seed[f"attention{sfx} + max-pool{sfx} + XGBoost"] = avg("attention" + sfx, "max-pool" + sfx, x)
    tests = [   # (arm, reference, question)
        ("attention + XGBoost", "XGBoost", "full: network + XGBoost vs XGBoost"),
        ("attention live + XGBoost", "XGBoost live", "1: live network + XGBoost vs live XGBoost"),
        ("attention live", "XGBoost live", "live network alone vs live XGBoost"),
        ("XGBoost live", "XGBoost", "live XGBoost vs full XGBoost"),
        ("attention live", "attention", "live network vs full network"),
        ("attention live + movement", "attention live", "2: movement, network alone"),
        ("attention live + movement + XGBoost", "attention live + XGBoost", "2: movement, averaged with XGBoost"),
        ("max-pool live + XGBoost", "XGBoost live", "live max-pool + XGBoost vs live XGBoost"),
        ("attention live + max-pool live + XGBoost", "attention live + XGBoost", "3: three-model average, live"),
        ("attention + max-pool + XGBoost", "attention + XGBoost", "3: three-model average, full"),
    ]
    day = storm_day(pred.block_start)
    counts, codes = day_weights(day, n=200)
    mean = {a: np.mean([v[s] for s in SEEDS], axis=0) for a, v in seed.items()}
    need = {a for t in tests for a in t[:2] if a in mean}
    boot = {a: resamples(y, mean[a], w, codes, counts) for a in sorted(need)}
    rows = []
    for a, ref, q in tests:
        if a not in mean or ref not in mean:
            print(f"skipped (missing arm): {q}", flush=True)
            continue
        r = {"question": q, "arm": a, "reference": ref, "pr_auc": weighted_ap(y, mean[a], w),
             "ref_pr_auc": weighted_ap(y, mean[ref], w)}
        r["gain"] = r["pr_auc"] / r["ref_pr_auc"] - 1
        r["gain_lo"], r["gain_hi"] = interval(boot[a] / boot[ref] - 1)
        better = 0
        for s in SEEDS:
            r[f"seed{s}"], r[f"ref_seed{s}"] = weighted_ap(y, seed[a][s], w), weighted_ap(y, seed[ref][s], w)
            better += r[f"seed{s}"] > r[f"ref_seed{s}"]
        r["seeds_better"] = better
        r["kept"] = bool(r["gain_lo"] > 0 and better >= 2)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(g.RESULTS / "gnn_live_2023.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[["question", "pr_auc", "ref_pr_auc", "gain", "gain_lo", "gain_hi", "seeds_better", "kept"]]
          .round(4).to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["net", "xgb", "judge"])
    p.add_argument("--arm", type=int, default=0, help="net: index into ARMS")
    a = p.parse_args()
    print(f"device {g.DEVICE}; bundle {g.BUNDLE}; root {g.data.ROOT}", flush=True)
    {"net": lambda: net(a.arm), "xgb": xgb, "judge": judge}[a.stage]()


if __name__ == "__main__":
    main()
