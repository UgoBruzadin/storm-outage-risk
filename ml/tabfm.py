"""More tabular foundation models against E55's XGBoost, Kumo Tabular (E58) and the graph network (E57b): E59.

Same rows, inputs, label, years and scoring as E58 (ml/kumo_tabular.py, imported here): the USA's training pool
(every outage, 10% of the rest, weighted), scored on every outage and 5% of the other decisions (weighted), the
newest HRRR run for 2024 (selection) and the mean of the five runs for 2025 (test).

E60 adds TabICL with fine-tuned weights (ml/tabfm_finetune.py), read with the same 20k context.

The models (pretrained, no training on our data; each reads a context of labelled rows and predicts new ones)
  TabICL v2     Inria, BSD-3 (tabicl-classifier-v2-20260212). Fixed context drawn as E58: every outage up to
                pos_share of it, the rest weighted draws; chances odds-shifted back to the table's rate
  TabDPT        Layer 6, Apache-2.0. Retrieval: for each decision, its context_size nearest training rows (faiss)
                from a 1 M-row draw of the pool at the pool's own outage share; odds-shifted the same way. Slow
                (tens of rows a second), so it scores eval_frac of the scored rows (a fixed, uniform draw)
                and is judged on those rows only
  TabPFN 2.5    Prior Labs, research licence; needs TABPFN_TOKEN (a one-time licence acceptance by the user)

References on the same rows: E55's XGBoost (E57a's cached chances, as E58), Kumo "small, 2% outages" (E58's cached
chances) and the graph network's attention arm and attention + XGBoost (E57b's cached chances, joined on county and
hour). Rule: E55's (gain of the seed-mean chances with a 95% storm-day range above zero, 2 of 3 seeds better).

  select   context from 2020-2023, scored on 2024; every arm judged against XGBoost and against E57b attention
  test     context from 2020-2024, scored once on 2025: the best arm of each model that ties or beats Kumo on 2024,
           alone and averaged with XGBoost

Usage: STORM_ROOT=<main checkout> pixi run -e tabfm python -m ml.tabfm select|test --arms ...
Writes ml/results/tabfm_<year>.csv (vs XGBoost) and tabfm_<year>_vs_gnn.csv; chances under
<STORM_ROOT>/data/cache/kumo/<area>/tabfm/ (a stopped run reuses them).
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from ml import data
from ml import kumo_tabular as kt

SEEDS = kt.SEEDS
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
XGB, KUMO = kt.XGB, "Kumo Tabular (E58)"
GNN, GNN_BLEND = "E57b attention", "E57b attention + XGBoost"
RESULTS = kt.RESULTS

ARMS = {
    "TabICL, 20k context, 2% outages": dict(model="tabicl", rows=20_000, pos_share=0.02, estimators=4),
    "TabICL, 20k context, 10% outages": dict(model="tabicl", rows=20_000, pos_share=0.10, estimators=4),
    "TabICL, 50k context, 2% outages": dict(model="tabicl", rows=50_000, pos_share=0.02, estimators=4),
    "TabDPT, retrieval 1024": dict(model="tabdpt", pool_rows=1_000_000, context_size=1024, batch=64,
                                   eval_frac=0.2),
    "TabPFN 2.5, 50k context, 2% outages": dict(model="tabpfn", rows=50_000, pos_share=0.02, estimators=4),
    # E60: the same 20k context, 10% outages, read by weights fine-tuned with ml/tabfm_finetune.py (a seed is a
    # fine-tuning run: the select run's checkpoint for 2024, the test run's for 2025)
    **{f"TabICL fine-tuned, {s:.0%} synthetic": dict(model="tabicl", rows=20_000, pos_share=0.10, estimators=4,
                                                     finetune=s) for s in (0.0, 0.25, 0.5)},
    # E62: Kumo "small" with E58's shipped context (50,000 rows, 2% outages, the same draws), read by weights
    # fine-tuned with ml/tabfm_finetune.py --model kumo
    **{f"Kumo fine-tuned, {s:.0%} synthetic": dict(model="kumo", size="small", rows=kt.CONTEXT, pos_share=0.02,
                                                   finetune=s) for s in (0.0, 0.25, 0.5)},
}


def cache_dir():
    d = kt.out_dir() / "tabfm"
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def eval_rows(meta, frac, year):
    """A fixed draw of frac of the scored rows (the same for every arm that uses it)."""
    if frac >= 1:
        return np.arange(len(meta))
    rng = np.random.default_rng(year)
    return np.sort(rng.choice(len(meta), int(round(frac * len(meta))), replace=False))


def shift_odds(p, shift):
    p = np.asarray(p, np.float64)
    odds = p / np.clip(1 - p, 1e-9, None) * shift
    return odds / (1 + odds)


def fit_predict(arm, pool, xs, seed):
    """One context (or retrieval pool) and seed -> chances for each matrix in xs."""
    t0 = time.time()
    if arm["model"] == "tabdpt":
        from tabdpt import TabDPTClassifier
        share = float(pool.y.mean())
        cx, cy, shift = kt.draw_context(pool, arm["pool_rows"], share, seed)
        m = TabDPTClassifier(context_reduction="retrieval", device=DEVICE, compile=False, verbose=False)
        m.fit(cx, cy)
        out = [shift_odds(m.predict_proba(np.asarray(x, np.float32), context_size=arm["context_size"],
                                          batch_size=arm["batch"], seed=seed)[:, 1], shift) for x in xs]
    elif arm["model"] == "kumo":
        from ml.tabfm_finetune import kumo_load
        cs = kt.context_seed(seed, 0)                    # E58's draw for this seed: only the weights differ
        cx, cy, shift = kt.draw_context(pool, arm["rows"], arm["pos_share"], cs)
        kt._MODELS.clear()
        kt._MODELS[arm["size"]] = kumo_load(arm.get("model_path"))
        out = kt.kumo_fit_predict(dict(size=arm["size"], estimators=1), cx, cy, shift, xs, cs)
        kt._MODELS.clear()
        m = None
    else:
        cx, cy, shift = kt.draw_context(pool, arm["rows"], arm["pos_share"], seed)
        if arm["model"] == "tabicl":
            from tabicl import TabICLClassifier
            m = TabICLClassifier(n_estimators=arm["estimators"], device=DEVICE, random_state=seed,
                                 model_path=arm.get("model_path"))
        else:
            from tabpfn import TabPFNClassifier
            m = TabPFNClassifier(n_estimators=arm["estimators"], device=DEVICE, random_state=seed,
                                 ignore_pretraining_limits=True)
        m.fit(cx, cy)
        out = []
        for x in xs:
            p = [m.predict_proba(np.asarray(x[i:i + 50_000], np.float32))[:, 1] for i in range(0, len(x), 50_000)]
            out.append(shift_odds(np.concatenate(p), shift))
    del m
    torch.cuda.empty_cache()
    print(f"  fit + predict {sum(len(x) for x in xs):,} rows: {time.time() - t0:.0f}s", flush=True)
    return out


def chances(name, meta, x, years, seed):
    """One arm and seed: the mean over HRRR versions of the chance for each of its scored rows (NaN elsewhere)."""
    path = cache_dir() / f"pred_{years[-1] + 1}_{slug(name)}_seed{seed}.npy"
    if path.exists():
        return np.load(path)
    arm = dict(ARMS[name])
    if "finetune" in arm:
        from ml.tabfm_finetune import ckpt_path
        ckpt = ckpt_path("select" if years[-1] == 2023 else "test", arm["finetune"], seed, arm["model"])
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt}: run ml.tabfm_finetune first")
        arm["model_path"] = str(ckpt)
    at = eval_rows(meta, arm.get("eval_frac", 1.0), years[-1] + 1)
    t0 = time.time()
    per = fit_predict(arm, kt.train_pool(years), [np.asarray(v[at]) for v in x.values()], seed)
    out = np.full(len(meta), np.nan)
    out[at] = np.mean(per, axis=0)
    np.save(path, out)
    print(f"{name}, seed {seed}: {len(at):,} decisions x {len(x)} versions in {time.time() - t0:.0f}s", flush=True)
    return out


def references(meta, x, years):
    """XGBoost, Kumo and the graph network on the same rows."""
    year = years[-1] + 1
    refs = {XGB: kt.xgb_chances(meta, x, years)}
    kumo = kt.out_dir()
    if all((kumo / f"pred_{year}_small_2pct_outages_seed{s}.npy").exists() for s in SEEDS):
        refs[KUMO] = {s: np.load(kumo / f"pred_{year}_small_2pct_outages_seed{s}.npy") for s in SEEDS}
    gnn = data.ROOT / "data" / "cache" / "gnn" / f"pred_{year}.parquet"
    if gnn.exists():
        cols = ["region_fips", "block_start"] + [f"attention|seed{s}" for s in SEEDS]
        g = pd.read_parquet(gnn, columns=cols)
        g["region_fips"] = g.region_fips.astype(str)
        j = meta[["region_fips", "block_start"]].merge(g, on=["region_fips", "block_start"], how="left",
                                                      validate="1:1")
        if j[f"attention|seed{SEEDS[0]}"].notna().all():
            refs[GNN] = {s: j[f"attention|seed{s}"].to_numpy() for s in SEEDS}
            refs[GNN_BLEND] = {s: (refs[GNN][s] + refs[XGB][s]) / 2 for s in SEEDS}
        else:
            print(f"graph network chances missing for {int(j.iloc[:, 2].isna().sum()):,} rows: left out", flush=True)
    return refs


def judge_on(meta, all_chances, names, year, reference):
    """kt.judge on the rows every named arm has (the eval subset for slow arms). The subset is a uniform draw, so
    its weights are left as they are: scaling them all by 1/frac changes no PR-AUC, and kt's storm-day bootstrap
    needs every outage at weight 1."""
    have = np.all([np.isfinite(all_chances[n][s]) for n in names for s in SEEDS], axis=0)
    frac = have.mean()
    sub = meta[have].reset_index(drop=True).copy()
    ch = {n: {s: all_chances[n][s][have] for s in SEEDS} for n in names}
    out = kt.judge(sub, ch, year, reference=reference)
    out["reference"], out["rows_share"] = reference, round(float(frac), 3)
    return out


def run(stage, arms):
    years = [2020, 2021, 2022, 2023] if stage == "select" else [2020, 2021, 2022, 2023, 2024]
    year = years[-1] + 1
    meta, x = kt.queries(year)
    print(f"{kt.area()} {year}: {len(meta):,} decisions, {int(meta.y.sum()):,} outages, {len(x)} HRRR version(s)",
          flush=True)
    refs = references(meta, x, years)
    all_ch = dict(refs)
    for a in arms:
        all_ch[a] = {s: chances(a, meta, x, years, s) for s in SEEDS}
    if stage == "test":
        for a in arms:
            all_ch[f"{a} + XGBoost"] = {s: (all_ch[a][s] + all_ch[XGB][s]) / 2 for s in SEEDS}
        arms = arms + [f"{a} + XGBoost" for a in arms]
    vs_xgb, vs_gnn = [], []
    full = [a for a in arms if ARMS.get(a.removesuffix(" + XGBoost"), {}).get("eval_frac", 1) >= 1]
    part = [a for a in arms if a not in full]
    for group in (full, part):
        if not group:
            continue
        names = list(refs) + group
        vs_xgb.append(judge_on(meta, all_ch, names, year, XGB))
        if GNN in refs:
            vs_gnn.append(judge_on(meta, all_ch, names, year, GNN_BLEND))
    pd.concat(vs_xgb).to_csv(RESULTS / f"tabfm_{year}.csv", index=False)
    if vs_gnn:
        pd.concat(vs_gnn).to_csv(RESULTS / f"tabfm_{year}_vs_gnn.csv", index=False)
    print(f"wrote {RESULTS / f'tabfm_{year}.csv'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "test"])
    p.add_argument("--arms", nargs="+", choices=list(ARMS), required=True)
    a = p.parse_args()
    print(f"device {DEVICE}; root {data.ROOT}; arms {a.arms}", flush=True)
    run(a.stage, a.arms)


if __name__ == "__main__":
    main()
