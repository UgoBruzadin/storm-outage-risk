"""E60 pilot: one fine-tuned TabICL checkpoint (25% synthetic, seed 0) on the 2024 rows. A first look, not E60's result.

Scores the select checkpoint from ml/tabfm_finetune.py on E59's 2024 rows (every outage, 5% of the rest, weighted),
read with the same 20,000-row context (10% outages, seed 0, 4 members) as TabICL as it ships, so only the weights
differ. Judged by kt.judge on seed 0 only, so "seeds better" is 0 or 1 and the plan's 2-of-3 rule can't apply.

  vs XGBoost         the gap E60 is trying to close
  vs TabICL shipped  what fine-tuning alone adds
  + XGBoost          the fine-tuned chances averaged with XGBoost's

Usage: STORM_ROOT=<main checkout> pixi run -e tabfm python -m ml.tabfm_pilot [--synth 0.25 --seed 0]
Writes ml/results/tabfm_pilot_2024.csv; chances cached under <STORM_ROOT>/data/cache/kumo/usa/tabfm/.
"""
import argparse

import numpy as np
import pandas as pd

from ml import kumo_tabular as kt
from ml import tabfm as tf
from ml.tabfm_finetune import ckpt_path

YEARS = [2020, 2021, 2022, 2023]
SHIPPED = "TabICL, 20k context, 10% outages"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synth", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    name = f"TabICL fine-tuned, {a.synth:.0%} synthetic (seed {a.seed} pilot)"
    ckpt = ckpt_path("select", a.synth, a.seed)
    meta, x = kt.queries(2024)
    print(f"2024: {len(meta):,} decisions, {int(meta.y.sum()):,} outages; checkpoint {ckpt}", flush=True)

    cache = tf.cache_dir() / f"pilot_2024_synth{round(100 * a.synth)}_seed{a.seed}.npy"
    if cache.exists():
        ft = np.load(cache)
    else:
        arm = dict(tf.ARMS[SHIPPED], model_path=str(ckpt))
        ft = np.mean(tf.fit_predict(arm, kt.train_pool(YEARS), [np.asarray(v) for v in x.values()], a.seed), axis=0)
        np.save(cache, ft)

    refs = tf.references(meta, x, YEARS)
    shipped = np.load(tf.cache_dir() / f"pred_2024_{tf.slug(SHIPPED)}_seed{a.seed}.npy")
    s = a.seed
    ch = {k: {s: v[s]} for k, v in refs.items()} | {SHIPPED: {s: shipped}, name: {s: ft},
                                                   f"{name} + XGBoost": {s: (ft + refs[tf.XGB][s]) / 2}}
    print("\nagainst XGBoost:", flush=True)
    out = [kt.judge(meta, ch, 2024, reference=tf.XGB).assign(reference=tf.XGB)]
    print("\nagainst TabICL as it ships (same context, pretrained weights):", flush=True)
    out.append(kt.judge(meta, {k: ch[k] for k in (SHIPPED, name)}, 2024, reference=SHIPPED).assign(reference=SHIPPED))
    path = tf.RESULTS / "tabfm_pilot_2024.csv"
    pd.concat(out).to_csv(path, index=False)
    print(f"\nwrote {path}", flush=True)


if __name__ == "__main__":
    main()
