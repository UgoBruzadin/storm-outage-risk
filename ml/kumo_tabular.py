"""NVIDIA Kumo Tabular, a pretrained tabular foundation model, against E55's XGBoost (docs/experiments.md, E58).

Kumo Tabular (structured-data-models, weights nvidia/Kumo-Tabular on Hugging Face) isn't trained on our data: it
reads a table of labelled rows (the context) and predicts new rows in one forward pass ("in-context learning").
It was pretrained on tables of up to 60,000 rows and 100 columns, and takes only numerical inputs. So it can't see
all 13 M training rows: each fit is a sample of them. Same inputs (E55's 110), label, years and scoring as E57a.

The context
  rows       CONTEXT rows from the training years: every outage up to pos_share of them, the rest drawn from the
             other decisions in proportion to their sampling weights (data.sampled_years). A seed draws a different
             context (and the model's own preprocessing shuffles).
  scale      a context with more outages than the table's 0.5% gives chances that are too high; each chance is
             shifted back on the odds scale by (table rate / context rate), so chances from different contexts
             (per-state arms) rank together. A shift doesn't change any one context's ranking.
  local      per-state arms fit one context per state, from that state's training rows only.
  inputs     all 110 as numbers (month, hour, SPC category and the 0/1 warnings included); missing values as NaN,
             which the model handles itself

  select  context from 2020-2023, scored on 2024 with the newest HRRR run (as E55/E57a); arms compared with E55's
          XGBoost fitted on the same years, by E55's rule (gain of the seed-mean chances with a 95% storm-day range
          above zero, and at least 2 of 3 seeds better)
  test    context from 2020-2024, scored once on 2025 with the mean of the five HRRR runs issued 2-6 hours before

Which decisions are scored: every one that was followed by a new outage, and NEG_FRAC of the rest, weighted
1/NEG_FRAC (PR-AUC and its ranges weighted). Missouri + Illinois: every decision (NEG_FRAC 1). The whole country:
NEG_FRAC 0.05, about 1.4 M of 25 M decisions, so a model that reads 4,000 rows a second can score it. XGBoost is
scored on exactly the same rows.

XGBoost
  usa     E57a's E55 XGBoost chances for every decision (data/cache/nn/pred_<year>.parquet: same training rows,
          seeds and settings), joined on county and hour
  mo-il   fitted here on the two states' rows with E55's settings, 3 seeds

Usage:
  STORM_ROOT=<repo>/data/smoke/root pixi run -e kumo python -m ml.kumo_tabular select --arms ...   (two states)
  STORM_ROOT=<repo> pixi run -e kumo python -m ml.kumo_tabular select --arms ...                    (USA)
  ... test --arms <chosen> [--blend]
  STORM_ROOT points at the data (the main checkout, or its two-state copy, ml/smoke.py, used here with all trees);
  results go to this checkout's ml/results/kumo_<area>_<year>.csv, caches to <STORM_ROOT>/data/cache/kumo/<area>/.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sdm
import torch
from sklearn.metrics import average_precision_score

from ml import data, models
from ml import forecast_test as ft
from ml.moving_window import FEATURES, PARAMS
from ml.uncertainty import day_weights, interval, storm_day

SEEDS = range(3)
CONTEXT = 50_000                                  # under the 60,000 rows Kumo Tabular was pretrained on
QUERY_BATCH = 20_000                              # fastest on an 8 GB RTX 3070 (2 GB peak at large size)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = Path(__file__).resolve().parent / "results"
XGB, BLEND = "E55 XGBoost", "Kumo + XGBoost"

# name: size, context outage share, the model's own ensemble members, one context per state, and bags: contexts
# drawn per seed and averaged (each a different sample of the training rows; bag 0 is the seed's own draw).
# The two-state 2024 runs, in order: 50% outages far below 10% (0.038 vs 0.070); then 5% 0.070 and 2% 0.072, so
# the ensemble, per-state and large arms are built on 2%, with 1% to see where the trend stops.
ARMS = {
    "small, 50% outages": dict(size="small", pos_share=0.50, estimators=1, local=False),
    "small, 10% outages": dict(size="small", pos_share=0.10, estimators=1, local=False),
    "small, 5% outages": dict(size="small", pos_share=0.05, estimators=1, local=False),
    "small, 2% outages": dict(size="small", pos_share=0.02, estimators=1, local=False),
    "small, 1% outages": dict(size="small", pos_share=0.01, estimators=1, local=False),
    "small, 2% outages, 4 contexts": dict(size="small", pos_share=0.02, estimators=1, local=False, bags=4),
    "small, 2% outages, 4 members": dict(size="small", pos_share=0.02, estimators=4, local=False),
    "small, 2% outages, per state": dict(size="small", pos_share=0.02, estimators=1, local=True),
    "large, 2% outages": dict(size="large", pos_share=0.02, estimators=1, local=False),
}


def context_seed(seed, bag):
    return seed if bag == 0 else 1000 * bag + seed


def area():
    """mo-il or usa, from the warehouse's states; STORM_AREA sets it where only the caches were copied (the HPC)."""
    if os.environ.get("STORM_AREA"):
        return os.environ["STORM_AREA"]
    return "mo-il" if data.warehouse_states() == ["17", "29"] else "usa"


def out_dir():
    d = data.ROOT / "data" / "cache" / "kumo" / area()
    d.mkdir(parents=True, exist_ok=True)
    return d


def features():
    """The headline's inputs (110), as the headline model sees them."""
    return data.resolve_features(FEATURES) + ft.WINDOW


def neg_frac():
    return 1.0 if area() == "mo-il" else 0.05


# ---------- the weighted storm-day bootstrap ----------

def pr_auc_resamples_weighted(y, p, w, codes, counts, block=50_000):
    """uncertainty.pr_auc_resamples with a weight per row (the sampled-out decisions' 1/NEG_FRAC): the alerts at
    each run end are a resample's sum over days of counts[d] x (weight of day d's rows ranked at or above it).
    Every outage is kept, so outages count 1 each as before."""
    order = np.argsort(-np.asarray(p), kind="stable")
    y = np.asarray(y)[order].astype(bool)
    p, codes, w = np.asarray(p)[order], np.asarray(codes)[order], np.asarray(w, dtype=float)[order]
    assert np.all(w[y] == 1), "outages must all be kept (weight 1)"
    n_days = counts.shape[1]
    run_end = np.flatnonzero(np.r_[p[1:] != p[:-1], True])
    tp_run = np.cumsum(y)[run_end]
    ends = run_end[np.diff(np.r_[0, tp_run]) > 0]
    c = counts.T.astype(float)
    by_day = np.argsort(codes, kind="stable")
    day_start = np.searchsorted(codes[by_day], np.arange(n_days + 1))
    cum_w = [np.r_[0, np.cumsum(w[by_day[day_start[d]:day_start[d + 1]]])] for d in range(n_days)]
    pos_rows = np.flatnonzero(y)
    pos_by_day = pos_rows[np.argsort(codes[pos_rows], kind="stable")]
    pos_start = np.searchsorted(codes[pos_by_day], np.arange(n_days + 1))
    total_tp = np.bincount(codes[y], minlength=n_days) @ c
    ap = np.zeros(len(counts))
    prev_tp = np.zeros(len(counts))
    for lo in range(0, len(ends), block):
        e = ends[lo:lo + block]
        n_rows = np.empty((len(e), n_days))
        n_pos = np.empty((len(e), n_days))
        for d in range(n_days):
            n_rows[:, d] = cum_w[d][np.searchsorted(by_day[day_start[d]:day_start[d + 1]], e, side="right")]
            n_pos[:, d] = np.searchsorted(pos_by_day[pos_start[d]:pos_start[d + 1]], e, side="right")
        tp, alerts = n_pos @ c, n_rows @ c
        precision = np.divide(tp, alerts, out=np.zeros_like(tp), where=alerts > 0)
        d_tp = np.diff(np.vstack([prev_tp, tp]), axis=0)
        ap += (d_tp * precision).sum(axis=0)
        prev_tp = tp[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return ap / total_tp


# ---------- the rows ----------

def train_pool(years):
    """The sampled training rows (inputs, y, weight, state), cached as Parquet: the whole country's take long."""
    path = out_dir() / f"train_{years[0]}_{years[-1]}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    t0 = time.time()
    train = ft.train_rows(years)
    keep = features() + ["region_fips", "block_start", "y", "weight"]
    train = train[keep].reset_index(drop=True)
    train["region_fips"] = train.region_fips.astype(str)
    train.to_parquet(path, index=False)
    print(f"training rows {years[0]}-{years[-1]}: {len(train):,}, {int(train.y.sum()):,} outages "
          f"({time.time() - t0:.0f}s)", flush=True)
    return train


def newest_run(f):
    return {"newest": ft.window_from_forecast(f, ft.RUN_AGE)}


def queries(year):
    """The scored decisions of `year` (every outage, neg_frac() of the rest): meta (county, hour, y, weight) and
    one float32 input matrix per HRRR version. Cached (npz + Parquet)."""
    d = out_dir() / f"queries_{year}"
    if (d / "meta.parquet").exists():
        meta = pd.read_parquet(d / "meta.parquet")
        versions = json.loads((d / "versions.json").read_text())
        return meta, {v: np.load(d / f"x_{i}.npy", mmap_mode="r") for i, v in enumerate(versions)}
    d.mkdir(parents=True, exist_ok=True)
    cols, frac, rng = features(), neg_frac(), np.random.default_rng(0)
    if year == ft.TEST_YEAR:
        states, versions = ft.states_2025(ft.five_runs, year=year), ft.RUN_NAMES
    else:
        states, versions = ft.states_2025(newest_run, year=year, require_actual=False), ["newest"]
    metas, xs = [], {v: [] for v in versions}
    for _, rows, _ in states:
        keep = (rows.y.to_numpy() == 1) | (rng.random(len(rows)) < frac)
        rows = rows[keep].reset_index(drop=True)
        m = rows[["region_fips", "block_start", "y"]].copy()
        m["region_fips"] = m.region_fips.astype(str)
        m["weight"] = np.where(m.y == 1, 1.0, 1 / frac)
        metas.append(m)
        for v in versions:
            xs[v].append(ft.with_version(rows, cols, v).to_numpy(np.float32))
    meta = pd.concat(metas, ignore_index=True)
    meta.to_parquet(d / "meta.parquet", index=False)
    (d / "versions.json").write_text(json.dumps(versions))
    for i, v in enumerate(versions):
        np.save(d / f"x_{i}.npy", np.concatenate(xs[v]))
    print(f"{year}: {len(meta):,} decisions scored, {int(meta.y.sum()):,} followed by a new outage", flush=True)
    return queries(year)


# ---------- XGBoost ----------

def xgb_chances(meta, x, years):
    """E55's XGBoost for each seed, mean over the HRRR versions: E57a's cached chances (usa) or fitted here."""
    if area() == "usa":
        year = int(pd.Timestamp(meta.block_start.iloc[0]).year)
        src = data.ROOT / "data" / "cache" / "nn" / f"pred_{year}.parquet"
        cols = [f"{XGB}|seed{s}" for s in SEEDS]
        pred = pd.read_parquet(src, columns=["region_fips", "block_start"] + cols)
        pred["region_fips"] = pred.region_fips.astype(str)
        out = meta[["region_fips", "block_start"]].merge(pred, on=["region_fips", "block_start"], how="left",
                                                         validate="1:1")
        assert out[cols].notna().all().all(), "E57a chances missing for some scored decisions"
        return {s: out[f"{XGB}|seed{s}"].to_numpy() for s in SEEDS}
    train = train_pool(years)
    cols, res = features(), {}
    for s in SEEDS:
        path = out_dir() / f"xgb_{years[0]}_{years[-1]}_seed{s}.json"
        m = models.build("xgboost", PARAMS | {"random_state": s})
        if path.exists():
            m.load_model(path)
        else:
            m.fit(train[cols], train.y, sample_weight=train.weight)
            m.save_model(path)
        res[s] = np.mean([m.predict_proba(pd.DataFrame(np.asarray(xv), columns=cols))[:, 1] for xv in x.values()],
                         axis=0)
        print(f"XGBoost seed {s} scored", flush=True)
    return res


# ---------- Kumo Tabular ----------

_MODELS = {}


def kumo(size):
    if size not in _MODELS:
        _MODELS.clear()
        torch.cuda.empty_cache()
        _MODELS[size] = sdm.models.KumoTabular(task="classification", size=size, device=DEVICE)
    return _MODELS[size]


def to_table(x, y=None):
    cols = [f"c{i}" for i in range(x.shape[1])]
    df = pd.DataFrame(np.asarray(x, dtype=np.float32), columns=cols)
    stypes = {c: "numerical" for c in cols}
    if y is not None:
        df["target"] = np.asarray(y, dtype=np.int64)
        stypes["target"] = "categorical"
    return sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(df, overrides=stypes), device=DEVICE)


def draw_context(pool, rows, pos_share, seed):
    """rows from `pool`: every outage up to pos_share of them, the rest weighted draws of the other decisions.
    Returns (x, y, odds shift to the table's rate)."""
    rng = np.random.default_rng(seed)
    y = pool.y.to_numpy() == 1
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    n_pos = min(len(pos), int(round(pos_share * rows)))
    n_neg = min(len(neg), rows - n_pos)
    w = pool.weight.to_numpy()[neg]
    pick = np.r_[rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False, p=w / w.sum())]
    rate = float((pool.weight.to_numpy() * y).sum() / pool.weight.sum())
    ctx_rate = n_pos / (n_pos + n_neg)
    shift = (rate / (1 - rate)) / (ctx_rate / (1 - ctx_rate))
    return pool[features()].to_numpy(np.float32)[pick], y[pick].astype(np.int64), shift


def kumo_fit_predict(arm, ctx_x, ctx_y, shift, xs, seed):
    """Fit one context, then the chance of an outage for every row of each matrix in xs (odds-shifted)."""
    model = kumo(arm["size"])
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    out = []
    with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        t = to_table(ctx_x, ctx_y)
        model.fit(x=t.drop_columns("target"), y=t[:, "target"], num_estimators=arm["estimators"], generator=gen)
        for x in xs:
            p = []
            for i in range(0, len(x), QUERY_BATCH):
                o = model.predict(to_table(x[i:i + QUERY_BATCH]))
                j = list(o.columns["numerical"] if isinstance(o.columns, dict) else
                         o.columns[sdm.Stype.numerical]).index("1")
                p.append(o.numerical[:, j].float().cpu().numpy())
            p = np.concatenate(p).astype(np.float64) if p else np.zeros(0)
            odds = p / np.clip(1 - p, 1e-9, None) * shift
            out.append(odds / (1 + odds))
    model.clear()
    return out


def kumo_chances(name, meta, x, years, seed):
    """One arm and seed: the mean over HRRR versions of the chance for every scored decision. Cached."""
    path = out_dir() / f"pred_{years[-1] + 1}_{name.replace(' ', '_').replace(',', '').replace('%', 'pct')}" \
                       f"_seed{seed}.npy"
    if path.exists():
        return np.load(path)
    arm = ARMS[name]
    pool = train_pool(years)
    rows = arm.get("rows", CONTEXT)
    t0 = time.time()
    bags = [context_seed(seed, b) for b in range(arm.get("bags", 1))]
    if not arm["local"]:
        per = []
        for cs in bags:
            cx, cy, shift = draw_context(pool, rows, arm["pos_share"], cs)
            per += kumo_fit_predict(arm, cx, cy, shift, list(x.values()), cs)
        chances = np.mean(per, axis=0)
    else:
        chances = np.full(len(meta), np.nan)
        state = meta.region_fips.str[:2].to_numpy()
        pool_state = pool.region_fips.str[:2].to_numpy()
        for s in sorted(set(state)):
            at = np.flatnonzero(state == s)
            per = []
            for cs in bags:
                cx, cy, shift = draw_context(pool[pool_state == s], rows, arm["pos_share"], cs)
                per += kumo_fit_predict(arm, cx, cy, shift, [np.asarray(v[at]) for v in x.values()], cs)
            chances[at] = np.mean(per, axis=0)
    np.save(path, chances)
    print(f"{name}, seed {seed}: {len(meta):,} decisions x {len(x)} versions in {time.time() - t0:.0f}s", flush=True)
    return chances


# ---------- judging ----------

def judge(meta, chances, year, reference=XGB):
    """E55's rule for each arm against `reference`: weighted PR-AUC of the seed-mean chances, a storm-day range,
    the gain's range, and how many seeds are better."""
    first = storm_day(pd.Series([pd.Timestamp(f"{year - 1}-12-31")]))[0]
    day = (storm_day(meta.block_start) - first).dt.days.to_numpy()
    counts, _ = day_weights(np.arange(day.max() + 1))
    y, w = meta.y.to_numpy(), meta.weight.to_numpy()

    def ap(p):
        return float(average_precision_score(y, p, sample_weight=w))

    mean = {a: np.mean(list(per.values()), axis=0) for a, per in chances.items()}
    boot = {a: pr_auc_resamples_weighted(y, p, w, day, counts) for a, p in mean.items()}
    rows = []
    for a, per in chances.items():
        r = {"area": area(), "year": year, "arm": a, "pr_auc": ap(mean[a])}
        r["pr_auc_lo"], r["pr_auc_hi"] = interval(boot[a])
        r |= {f"pr_auc_seed{s}": ap(p) for s, p in per.items()}
        if a != reference:
            r["gain"] = r["pr_auc"] / ap(mean[reference]) - 1
            r["gain_lo"], r["gain_hi"] = interval(boot[a] / boot[reference] - 1)
            r["better_share"] = float(np.mean(boot[a] > boot[reference]))
            r["seeds_better"] = int(sum(ap(p) > ap(chances[reference][s]) for s, p in per.items()))
            r["kept"] = bool(r["gain_lo"] > 0 and r["seeds_better"] >= 2)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["decisions"], out["outages"] = len(meta), int(y.sum())
    out["neg_frac"] = neg_frac()
    print(out[["arm", "pr_auc", "pr_auc_lo", "pr_auc_hi", "gain", "gain_lo", "gain_hi", "seeds_better"]]
          .round(4).to_string(index=False), flush=True)
    return out


def run(stage, arms, blend):
    years = [2020, 2021, 2022, 2023] if stage == "select" else [2020, 2021, 2022, 2023, 2024]
    year = years[-1] + 1
    meta, x = queries(year)
    print(f"{area()} {year}: {len(meta):,} decisions, {int(meta.y.sum()):,} outages, "
          f"{len(x)} HRRR version(s)", flush=True)
    chances = {XGB: xgb_chances(meta, x, years)}
    for a in arms:
        chances[a] = {s: kumo_chances(a, meta, x, years, s) for s in SEEDS}
    if blend:
        best = arms[0]
        chances[BLEND] = {s: (chances[best][s] + chances[XGB][s]) / 2 for s in SEEDS}
    res = judge(meta, chances, year)
    path = RESULTS / f"kumo_{area()}_{year}.csv"
    if path.exists():                                    # keep arms run earlier
        old = pd.read_csv(path)
        res = pd.concat([old[~old.arm.isin(res.arm)], res], ignore_index=True)
    res.to_csv(path, index=False)
    print(f"wrote {path}", flush=True)


def cross(smoke_root):
    """The national models on Missouri + Illinois 2025, against the two-state ones, on the same decisions: the USA
    sample's Missouri + Illinois rows (every outage, 5% of the rest). Needs both test stages run (and STORM_ROOT at
    the national data). XGBoost: E57a's national chances, and the two-state models' saved files; Kumo: the cached
    chances of "small, 2% outages". Reference: the two-state XGBoost. -> ml/results/kumo_mo-il_2025_cross.csv"""
    usa, moil = out_dir(), Path(smoke_root) / "data" / "cache" / "kumo" / "mo-il"
    arm = "pred_2025_small_2pct_outages"
    meta, _ = queries(ft.TEST_YEAR)
    keep = meta.region_fips.str[:2].isin(["17", "29"]).to_numpy()
    xgb_usa = xgb_chances(meta, {}, None)
    chances = {"XGBoost, USA": {s: xgb_usa[s][keep] for s in SEEDS},
               "Kumo, USA context": {s: np.load(usa / f"{arm}_seed{s}.npy")[keep] for s in SEEDS}}
    meta = meta[keep].reset_index(drop=True)
    m2 = pd.read_parquet(moil / "queries_2025" / "meta.parquet")
    at = meta[["region_fips", "block_start"]].merge(m2[["region_fips", "block_start"]].reset_index(),
                                                    on=["region_fips", "block_start"], how="left", validate="1:1")
    assert at["index"].notna().all()
    at = at["index"].to_numpy()
    versions = json.loads((moil / "queries_2025" / "versions.json").read_text())
    x = [np.load(moil / "queries_2025" / f"x_{i}.npy", mmap_mode="r") for i in range(len(versions))]
    cols, xgb_moil = features(), {}
    for s in SEEDS:
        m = models.build("xgboost", PARAMS | {"random_state": s})
        m.load_model(moil / f"xgb_2020_2024_seed{s}.json")
        xgb_moil[s] = np.mean([m.predict_proba(pd.DataFrame(np.asarray(v[at]), columns=cols))[:, 1] for v in x],
                              axis=0)
    chances = {"XGBoost, MO-IL only": xgb_moil,
               "Kumo, MO-IL context": {s: np.load(moil / f"{arm}_seed{s}.npy")[at] for s in SEEDS}} | chances
    res = judge(meta, chances, ft.TEST_YEAR, reference="XGBoost, MO-IL only").assign(area="mo-il, cross")
    res.to_csv(RESULTS / "kumo_mo-il_2025_cross.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prep", "select", "test", "cross"],
                        help="prep: only the cached training pools and scored decisions (CPU), for both stages; "
                             "cross: the national models on Missouri + Illinois 2025 (after both tests)")
    parser.add_argument("--smoke-root", default=str(data.ROOT / "data" / "smoke" / "root"),
                        help="cross: the two-state copy holding the two-state caches")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=[])
    parser.add_argument("--blend", action="store_true", help="also the first arm averaged with XGBoost")
    args = parser.parse_args()
    print(f"device {DEVICE}; {len(features())} inputs; root {data.ROOT}; area {area()}", flush=True)
    if args.stage == "prep":
        for years in ([2020, 2021, 2022, 2023], [2020, 2021, 2022, 2023, 2024]):
            train_pool(years)
            meta, _ = queries(years[-1] + 1)
            print(f"{years[-1] + 1}: {len(meta):,} decisions, {int(meta.y.sum()):,} outages", flush=True)
        return
    if args.stage == "cross":
        cross(args.smoke_root)
        return
    run(args.stage, args.arms, args.blend)


if __name__ == "__main__":
    main()
