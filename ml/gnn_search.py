"""Tuning the attention graph network's settings on 2023 (docs/experiments.md, E61).

E57b's network was used with the settings it was first written with. This searches them, multi-round messages
included, without touching 2024 or 2025: trained on 2020-2022, scored after every epoch on 2023's rows (the
sampled, weighted training rows of 2023, with the weather that actually happened; HRRR forecasts come in only at
the 2024 check). The arm is attention, E57b's best.

  search   Optuna trials into one shared study, one seed each; several workers at once (one Slurm task each).
           TPE picks the settings; E57b's own settings are the first trial, so the search starts from them. A
           trial stops early when its score at an epoch (from the 3rd) is below the median of earlier trials at
           that epoch, when it runs out of GPU memory, or when its epochs would take more than MAX_HOURS
  confirm  one setting (--pick 0 = E57b's, 1..TOP = the best trials by score) with 3 new seeds, scored every epoch
           on 2023; the epoch count is then chosen from the seeds' mean, as in E57b
  summary  the confirmed settings side by side: ml/results/gnn_search_confirm_summary.csv
  refit    the summary's best setting (not E57b's) trained on 2020-2023 with seeds 0-2 for its chosen epochs (Keck)
  check2024  those three networks on every 2024 decision against E57b's attention arm, alone and averaged with
           XGBoost, by E55's rule: ml/results/gnn_search_2024.csv (local: needs the warehouse and HRRR)

Usage (STORM_GNN_BUNDLE=<ml/gnn_bundle.py folder> on Keck; STORM_ROOT=<main checkout> locally):
  pixi run -e nn python -m ml.gnn_search search --trials 10 [--total 40] [--quick]
  pixi run -e nn python -m ml.gnn_search confirm --pick 1
  pixi run -e nn python -m ml.gnn_search summary
Writes ml/results/gnn_search_trials.csv (every trial: settings, epoch scores, state),
gnn_search_confirm_pick<n>.csv; the study under <STORM_ROOT>/data/cache/gnn/search/.
"""
import argparse
import json
import os
import time

import numpy as np
import optuna
import pandas as pd
import pyarrow.parquet as pq
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from ml import forecast_test as ft
from ml import gnn_counties as g

KIND = "attention"
TRAIN, VAL = [2020, 2021, 2022], 2023
TOTAL, TOP, MAX_HOURS = 40, 5, 4.0
CONFIRM_SEEDS = [1, 2, 3]                                    # not seed 0, which every trial used
WIDTHS = {"256-128-64": (256, 128, 64), "512-256-128": (512, 256, 128), "1024-512-256": (1024, 512, 256)}
FOLDER = g.OUT / "search"
STUDY = "e61-attention-v2"                 # v1 stopped trials after epoch 1 (n_warmup_steps=1)


def space(trial):
    """The settings a trial tries; see gnn_counties.DEFAULTS for what each one is."""
    rounds = trial.suggest_int("rounds", 1, 3)
    return dict(
        lr=trial.suggest_float("lr", 2e-4, 5e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        county_drop=trial.suggest_float("county_drop", 0.0, 0.3),
        batch=trial.suggest_categorical("batch", [2048, 4096, 8192, 16384]),
        width=WIDTHS[trial.suggest_categorical("width", list(WIDTHS))],
        d=trial.suggest_categorical("d", [32, 64, 128]),
        heads=trial.suggest_categorical("heads", [2, 4, 8]),
        rounds=rounds,
        # links read per county from the 2nd round on; 3 rounds of 8 took 43x one round's time (2% check), so
        # 3 rounds read 4 (about the cost of 2 rounds of 16)
        fanout={1: 16, 2: trial.suggest_categorical("fanout", [8, 16]) if rounds == 2 else 16, 3: 4}[rounds],
        epochs=trial.suggest_categorical("epochs", [4, 6, 8]),
    )


E57B = dict(lr=1e-3, weight_decay=1e-4, dropout=0.2, county_drop=0.1, batch=8192, width="512-256-128", d=64,
            heads=4, rounds=1, epochs=6)


def as_hp(params):
    """Optuna's stored params -> train()'s settings."""
    hp = dict(params)
    hp["width"] = WIDTHS[hp["width"]]
    hp["fanout"] = {1: 16, 2: hp.get("fanout", 16), 3: 4}[hp["rounds"]]
    return hp


def storage(name=STUDY):
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = str(FOLDER / f"{name}.journal")
    return JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))


def load(quick=False):
    """The graph, the grid on the GPU for 2020-2023, training rows 2020-2022 and 2023's rows."""
    graph, grid, scale, cols, prep, rows, base = g.setup(TRAIN, extra=1)
    val_df = g.bundle_rows([VAL]) if g.BUNDLE is not None else ft.train_rows([VAL])
    if quick:                                  # a few minutes: does every setting run, and how fast
        keep = np.random.default_rng(0).random(len(rows)) < 0.02
        for a in ("num", "cats", "region", "hour", "y", "w"):
            setattr(rows, a, getattr(rows, a)[keep])
        val_df = val_df.sample(frac=0.05, random_state=0)
    val = g.Rows(val_df.reset_index(drop=True), prep, graph)
    print(f"2023 rows: {len(val):,}, {int(val.y.sum()):,} outages", flush=True)
    return dict(graph=graph, grid=grid, scale=scale, prep=prep, rows=rows, base=base, val=val)


def fit(d, hp, seed, on_epoch=None):
    return g.train(KIND, d["rows"], d["prep"].sizes, d["base"], d["grid"], d["scale"], d["graph"], seed,
                   int(hp["epochs"]), val=d["val"], hp=hp, on_epoch=on_epoch, label="2023")[1]


def export(study):
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    out = g.RESULTS / ("gnn_search_trials.csv" if study.study_name == STUDY else f"{study.study_name}.csv")
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out)


def search(trials, total, quick):
    d = load(quick)
    name = f"{STUDY}-quick" if quick else STUDY                  # quick runs never enter the real study
    study = optuna.create_study(study_name=name, storage=storage(name), direction="maximize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=int(time.time()) % 2**31),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=3))
    if not study.trials:
        study.enqueue_trial(E57B)

    def objective(trial):
        hp = space(trial)
        t0, scores = time.time(), []

        def on_epoch(epoch, score):
            scores.append(score)
            trial.set_user_attr("scores", [round(s, 5) for s in scores])
            trial.report(score, epoch)
            hours = (time.time() - t0) / 3600 * hp["epochs"] / epoch
            if trial.should_prune() or hours > MAX_HOURS:
                trial.set_user_attr("stopped", "median" if trial.should_prune() else f"{hours:.1f} h")
                raise optuna.TrialPruned()

        try:
            fit(d, hp, seed=0, on_epoch=on_epoch)
        finally:
            torch.cuda.empty_cache()
        trial.set_user_attr("best_epoch", int(np.argmax(scores)) + 1)
        return max(scores)

    done = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    study.optimize(objective, n_trials=trials, catch=(torch.OutOfMemoryError,),
                   callbacks=[optuna.study.MaxTrialsCallback(total, states=done), lambda s, t: export(s)])
    export(study)


def picks():
    """0 = E57b's settings; 1..TOP = the completed trials with the best scores."""
    study = optuna.load_study(study_name=STUDY, storage=storage())
    best = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
                  key=lambda t: t.value, reverse=True)
    out = [("E57b", E57B)] + [(f"trial {t.number}", t.params) for t in best if t.params != E57B][:TOP]
    return out


def confirm(pick):
    name, params = picks()[pick]
    hp = as_hp(params)
    d = load()
    path = g.RESULTS / f"gnn_search_confirm_pick{pick}.csv"      # one file per pick: picks run at once
    parts = []
    for seed in CONFIRM_SEEDS:
        scores = fit(d, hp, seed)
        parts.append(pd.DataFrame({"setting": name, "params": json.dumps(params), "seed": seed,
                                   "epoch": range(1, len(scores) + 1), "pr_auc": scores}))
        pd.concat(parts, ignore_index=True).to_csv(path, index=False)


def summary():
    df = pd.concat([pd.read_csv(f) for f in sorted(g.RESULTS.glob("gnn_search_confirm_pick*.csv"))],
                   ignore_index=True)
    out = []
    for name, s in df.groupby("setting", sort=False):
        curve = s.groupby("epoch").pr_auc.agg(["mean", "min", "max", "count"])
        e = int(curve["mean"].idxmax())
        out.append({"setting": name, "params": s.params.iloc[0], "epochs": e, "seeds": int(curve.loc[e, "count"]),
                    "pr_auc_2023": curve.loc[e, "mean"], "seed_min": curve.loc[e, "min"],
                    "seed_max": curve.loc[e, "max"]})
    out = pd.DataFrame(out).sort_values("pr_auc_2023", ascending=False)
    ref = out.loc[out.setting == "E57b", "pr_auc_2023"]
    if len(ref):
        out["vs_e57b"] = out.pr_auc_2023 / float(ref.iloc[0]) - 1
    out.to_csv(g.RESULTS / "gnn_search_confirm_summary.csv", index=False)
    print(out.drop(columns="params").round(4).to_string(index=False), flush=True)


def winner():
    """The confirm summary's best setting other than E57b's: (name, train() settings with its chosen epochs)."""
    s = pd.read_csv(g.RESULTS / "gnn_search_confirm_summary.csv")
    top = s[s.setting != "E57b"].iloc[0]
    hp = as_hp(json.loads(top.params))
    hp["epochs"] = int(top.epochs)                 # the cosine schedule's length is the chosen epoch count
    return top.setting, hp


def refit():
    """The winner trained on 2020-2023 with E57b's seeds (0-2), as E57b's attention arm was for 2024 (Keck)."""
    name, hp = winner()
    years = [2020, 2021, 2022, 2023]
    graph, grid, scale, cols, prep, rows, base = g.setup(years, extra=0)
    folder = FOLDER / "refit"
    folder.mkdir(parents=True, exist_ok=True)
    for s in g.SEEDS:
        t0 = time.time()
        net, _ = g.train(KIND, rows, prep.sizes, base, grid, scale, graph, s, hp["epochs"], hp=hp)
        torch.save(net.state_dict(), folder / f"tuned_seed{s}.pt")
        print(f"{name} seed {s}: {hp['epochs']} epochs ({time.time() - t0:.0f}s)", flush=True)
    (folder / "tuned.json").write_text(json.dumps({"setting": name, "hp": hp}))


def check2024():
    """The refitted winner on every 2024 decision (window weather averaged over the HRRR versions, as E57b),
    judged by E55's rule against E57b's attention arm, E57a's network and E55's XGBoost (E57b's cached chances
    for the same decisions), alone and averaged with XGBoost. Local: needs the warehouse."""
    folder = FOLDER / "refit"
    info = json.loads((folder / "tuned.json").read_text())
    hp = info["hp"]
    hp["width"] = tuple(hp["width"])
    graph, grid, scale, cols, prep, rows, base = g.setup([2020, 2021, 2022, 2023], extra=1)
    del rows
    nets = {}
    for s in g.SEEDS:
        net = g.GraphNet(KIND, d_nb=2 * len(g.GRID) + 5, hp=hp, **prep.sizes).to(g.DEVICE)
        net.load_state_dict(torch.load(folder / f"tuned_seed{s}.pt", map_location=g.DEVICE))
        nets[("tuned attention", s)] = net
    pred = g.score_year(2024, cols, prep, nets, grid, scale, graph)
    path = g.OUT / "pred_2024.parquet"                                  # E57b's select stage (3.6 GB)
    keep = ["region_fips", "block_start"] + [c for c in pq.read_schema(path).names
                                             if c.startswith((KIND + "|", g.HANDMADE, g.XGB))]
    old = pd.read_parquet(path, columns=keep)
    n = len(pred)
    pred = pred.merge(old, on=["region_fips", "block_start"], how="inner", validate="1:1")
    print(f"2024: {len(pred):,} of {n:,} decisions also scored by E57b", flush=True)
    seeds = list(g.SEEDS)
    for a in ("tuned attention", KIND):
        for s in seeds:
            pred[f"{a} + XGBoost|seed{s}"] = (pred[f"{a}|seed{s}"] + pred[f"{g.XGB}|seed{s}"]) / 2
    pred.to_parquet(FOLDER / "pred_2024_tuned.parquet", index=False)
    out = pd.concat([
        g.judge(pred, ["tuned attention"], seeds, 2024, [KIND, g.HANDMADE, g.XGB]),
        g.judge(pred, ["tuned attention + XGBoost"], seeds, 2024, [KIND + " + XGBoost", g.XGB])],
        ignore_index=True)
    out.insert(1, "setting", info["setting"])
    out.to_csv(g.RESULTS / "gnn_search_2024.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["search", "confirm", "summary", "refit", "check2024"])
    p.add_argument("--trials", type=int, default=10, help="search: trials this worker runs at most")
    p.add_argument("--total", type=int, default=TOTAL, help="search: stop once the study has this many")
    p.add_argument("--quick", action="store_true", help="search: 2%% of the rows, to check settings run")
    p.add_argument("--pick", type=int, default=0, help="confirm: 0 = E57b's settings, 1..5 = the best trials")
    a = p.parse_args()
    print(f"device {g.DEVICE}; bundle {g.BUNDLE}; root {g.data.ROOT}", flush=True)
    if a.stage == "search":
        search(a.trials, a.total, a.quick)
    elif a.stage == "confirm":
        confirm(a.pick)
    elif a.stage == "summary":
        summary()
    elif a.stage == "refit":
        refit()
    else:
        check2024()


if __name__ == "__main__":
    main()
