"""Figures and tables of the graph networks tried (E57b, E61, E63) -> docs/figures/networks/, docs/networks.md.

Reads only ml/results/*.csv. Usage: pixi run -e nn python -m ml.figures_networks
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "ml" / "results"
FIG = ROOT / "docs" / "figures" / "networks"
DOC = ROOT / "docs" / "networks.md"

# reference palette (dataviz skill): categorical slots 1-3, text inks, recessive grey
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, REF = "#191919", "#666666", "#e5e5e5", "#9c9c9c"

LABEL = {   # one plain name per arm
    "E57a network (hand-made neighbours)": "hand-made neighbour inputs (E57a)",
    "none": "no neighbours",
    "mean": "mean of neighbours",
    "gated": "gated",
    "max-pool": "max-pool",
    "attention": "attention",
    "E55 XGBoost": "XGBoost (E55)",
    "attention + XGBoost": "attention + XGBoost average",
}


def style(ax, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(REF)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def title(fig, main, sub):
    """Title and subtitle at fixed inches from the top; returns the top of the plotting area for tight_layout."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, main, ha="left", va="top", fontsize=12, color=INK, fontweight="bold")
    fig.text(0.01, 1 - 0.42 / h, sub, ha="left", va="top", fontsize=9, color=INK2)
    return 1 - 0.7 / h


def forest(ax, names, gain, lo, hi, colors):
    y = np.arange(len(names))[::-1]
    ax.axvline(0, color=REF, lw=1)
    for yi, g, a, b, c in zip(y, gain, lo, hi, colors, strict=True):
        ax.plot([a * 100, b * 100], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(g * 100, yi, "o", ms=8, color=c, mec="white", mew=2)
        ax.text(b * 100 + 0.3, yi, f"{g * 100:+.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, names, fontsize=9, color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(REF)
    ax.tick_params(colors=INK2, labelsize=9, left=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------- 1. how to combine the neighbours (E57b) ----------

def fig_kinds():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    order = ["none", "mean", "gated", "max-pool", "attention", "E55 XGBoost", "attention + XGBoost"]
    for ax, year in zip(axes, (2024, 2025), strict=True):
        d = pd.read_csv(RES / f"gnn_{year}.csv").set_index("arm")
        arms = [a for a in order if a in d.index]
        colors = [ORANGE if "XGBoost" in a and a != "E55 XGBoost" else (REF if a == "E55 XGBoost" else BLUE)
                  for a in arms]
        forest(ax, [LABEL[a] for a in arms], d.loc[arms, "vs_handmade_gain"], d.loc[arms, "vs_handmade_lo"],
               d.loc[arms, "vs_handmade_hi"], colors)
        ax.set_title(f"{year}" + (" (scored once)" if year == 2025 else ""), loc="left", fontsize=10, color=INK)
        ax.set_xlabel("gain over hand-made neighbour inputs (95% storm-day range)", color=INK2, fontsize=8.5)
    top = title(fig, "Letting the network learn from neighbouring counties beats hand-made neighbour inputs",
                "E57b: each arm's gain over E57a, the same network fed hand-made neighbour summaries. Mean of 3 "
                "seeds.\nBlue: graph networks. Orange: attention averaged with XGBoost. Grey: XGBoost alone.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(FIG / "1_neighbour_kinds.png", dpi=160)
    plt.close(fig)


def fig_epochs():
    d = pd.read_csv(RES / "gnn_2024_epochs.csv")
    m = d.groupby(["arm", "epoch"]).pr_auc.agg(["mean", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for arm, c, dy in (("none", REF, 0), ("max-pool", AQUA, -0.00025), ("attention", BLUE, 0.00025)):
        s = m[m.arm == arm]
        ax.fill_between(s.epoch, s["min"], s["max"], color=c, alpha=0.12, lw=0)
        ax.plot(s.epoch, s["mean"], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.text(6.12, s["mean"].iloc[-1] + dy, LABEL[arm], va="center", fontsize=9, color=INK)
    ax.set_xlim(0.8, 7.0)
    ax.set_xticks(range(1, 7))
    style(ax, "epoch (passes over 2020-2023)", "2024 PR-AUC")
    top = title(fig, "Every network stops improving after about 3 epochs",
                "E57b, 2024 PR-AUC after each epoch: line = mean of 3 seeds, band = lowest to highest seed")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(FIG / "2_epochs.png", dpi=160)
    plt.close(fig)


# ---------- 2. the search (E61) ----------

def fig_search():
    t = pd.read_csv(RES / "gnn_search_trials.csv")
    e57b = t.loc[t.number == 0, "value"].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.axhline(e57b, color=REF, lw=1, ls="--")
    ax.text(t.number.max() + 0.8, e57b, "E57b's settings\n(trial 0)", va="center", fontsize=8.5, color=INK2)
    for r, c in ((1, BLUE), (2, ORANGE), (3, AQUA)):
        for state, filled in (("COMPLETE", True), ("PRUNED", False)):
            s = t[(t.params_rounds == r) & (t.state == state)]
            ax.plot(s.number, s.value, "o", ms=8, color=c, mfc=c if filled else "white", mew=1.8,
                    label=f"{r} round{'s' if r > 1 else ''}, {'finished' if filled else 'stopped early'}")
    ax.set_xlim(-1, t.number.max() + 6)
    style(ax, "trial (in the order run)", "2023 PR-AUC, seed 0")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    top = title(fig, f"{len(t)} settings tried: the best beat E57b's by about 1% on one seed; more rounds did worse",
                "E61: Optuna search on 2023 (trained on 2020-2022). Hollow = stopped early by the median rule "
                "(its score when stopped)")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(FIG / "3_search_trials.png", dpi=160)
    plt.close(fig)


def fig_confirm():
    c = pd.read_csv(RES / "gnn_search_confirm_summary.csv")
    c = c.sort_values("pr_auc_2023")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(c))
    for yi, r in zip(y, c.itertuples(), strict=True):
        col = REF if r.setting == "E57b" else BLUE
        ax.plot([r.seed_min, r.seed_max], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.pr_auc_2023, yi, "o", ms=8, color=col, mec="white", mew=2)
        ax.text(r.seed_max + 0.00005, yi, f"{r.pr_auc_2023:.4f} ({r.vs_e57b * 100:+.1f}%)", va="center",
                fontsize=8.5, color=INK)
    ax.set_yticks(y, c.setting, fontsize=9, color=INK)
    ax.set_xlim(c.seed_min.min() - 0.0003, c.seed_max.max() + 0.0012)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(REF)
    ax.tick_params(colors=INK2, labelsize=9, left=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("2023 PR-AUC, 3 new seeds: dot = mean, line = lowest to highest seed", color=INK2, fontsize=9)
    top = title(fig, "On new seeds the best trials gain at most 0.4% over E57b",
                "E61: the top 5 trials on 3 new seeds. The best, trial 24, then lost 0.8% on 2024, so E57b's "
                "settings stay.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(FIG / "4_search_confirm.png", dpi=160)
    plt.close(fig)


# ---------- 3. without outage data (E63) ----------

def fig_live():
    d = pd.read_csv(RES / "gnn_live_2023.csv")
    h = pd.read_csv(RES / "live_usa_gnn_2025.csv").set_index("model")
    names = {
        "full: network + XGBoost vs XGBoost": "attention + XGBoost vs XGBoost (with outage data)",
        "1: live network + XGBoost vs live XGBoost": "attention + XGBoost vs XGBoost (no outage data)",
        "live max-pool + XGBoost vs live XGBoost": "max-pool + XGBoost vs XGBoost (no outage data)",
        "live network alone vs live XGBoost": "attention alone vs XGBoost (no outage data)",
        "2: movement, averaged with XGBoost": "adding storm movement (to the average)",
        "3: three-model average, live": "adding max-pool as a third model",
    }
    d = d[d.question.isin(names)].set_index("question").loc[list(names)]
    rows = [(names[q], r.gain, r.gain_lo, r.gain_hi, ORANGE if "+ XGBoost vs" in names[q] else BLUE)
            for q, r in d.iterrows()]
    k = h.loc["live network + XGBoost"]
    rows.insert(2, ("2025 held out: attention + XGBoost vs XGBoost (no outage data)", k.vs_xgb_gain, k.vs_xgb_lo,
                    k.vs_xgb_hi, AQUA))
    fig, ax = plt.subplots(figsize=(10, 5))
    forest(ax, *zip(*[(r[0], r[1], r[2], r[3], r[4]) for r in rows], strict=True))
    ax.set_xlabel("PR-AUC gain (95% storm-day range)", color=INK2, fontsize=9)
    top = title(fig, "Without outage data the network still adds about 3% to XGBoost",
                "E63 on 2023. Orange: averages with XGBoost. Blue: other tests; storm movement and a third model add "
                "nothing.\nAqua: the live model held out on every 2025 decision (a second look at 2025).")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(FIG / "5_without_outage_data.png", dpi=160)
    plt.close(fig)


# ---------- tables ----------

def pct(x):
    return "" if pd.isna(x) else f"{x * 100:+.1f}%"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def tables():
    t = pd.read_csv(RES / "gnn_search_trials.csv")
    v1 = pd.read_csv(RES / "gnn_search_trials_v1.csv")
    conf = pd.read_csv(RES / "gnn_search_confirm_summary.csv")
    chk = pd.read_csv(RES / "gnn_search_2024.csv")

    space = pd.DataFrame([
        ("learning rate", "0.0002 to 0.005 (log scale)", "0.001"),
        ("weight decay", "0.000001 to 0.01 (log scale)", "0.0001"),
        ("dropout", "0 to 0.4", "0.2"),
        ("county drop (share of counties' IDs hidden)", "0 to 0.3", "0.1"),
        ("batch size", "2,048 / 4,096 / 8,192 / 16,384", "8,192"),
        ("layer widths", "256-128-64 / 512-256-128 / 1024-512-256", "512-256-128"),
        ("message size (d)", "32 / 64 / 128", "64"),
        ("attention heads", "2 / 4 / 8", "4"),
        ("message rounds", "1 / 2 / 3", "1"),
        ("neighbours per county", "16 (1 round), 8 or 16 (2 rounds), 4 (3 rounds)", "16"),
        ("epochs", "4 / 6 / 8", "6"),
    ], columns=["Setting", "Range searched", "E57b (kept)"])

    by_r = (t.assign(state=t.state.map({"COMPLETE": "finished", "PRUNED": "stopped early"}))
            .groupby(["params_rounds", "state"]).value.agg(["count", "max", "median"]).reset_index())
    by_r.columns = ["Rounds", "Trials", "Count", "Best 2023 PR-AUC", "Median"]
    for c in ("Best 2023 PR-AUC", "Median"):
        by_r[c] = by_r[c].map("{:.4f}".format)

    top = t[t.state == "COMPLETE"].sort_values("value", ascending=False)
    top = pd.DataFrame({
        "Trial": top.number.map(lambda n: f"{n} (E57b)" if n == 0 else str(n)),
        "2023 PR-AUC": top.value.map("{:.4f}".format),
        "Rounds": top.params_rounds, "LR": top.params_lr.map("{:.5f}".format),
        "Weight decay": top.params_weight_decay.map("{:.1e}".format), "Dropout": top.params_dropout.round(2),
        "County drop": top.params_county_drop.round(2), "Batch": top.params_batch, "Width": top.params_width,
        "d": top.params_d, "Heads": top.params_heads, "Epochs": top.params_epochs,
        "Best epoch": top.user_attrs_best_epoch.astype("Int64"),
    })

    cf = conf.copy()
    p = cf.params.map(json.loads)
    cf = pd.DataFrame({
        "Setting": cf.setting, "2023 PR-AUC (3 new seeds)": cf.pr_auc_2023.map("{:.4f}".format),
        "Seed range": [f"{a:.4f}-{b:.4f}" for a, b in zip(cf.seed_min, cf.seed_max, strict=True)],
        "vs E57b": cf.vs_e57b.map(pct),
        "LR": p.map(lambda x: f"{x['lr']:.5f}"), "Dropout": p.map(lambda x: round(x["dropout"], 2)),
        "Batch": p.map(lambda x: x["batch"]), "Width": p.map(lambda x: x["width"]), "d": p.map(lambda x: x["d"]),
        "Epochs": cf.epochs,
    })

    ck = chk.drop_duplicates("arm").set_index("arm")
    check = pd.DataFrame([
        ("attention, E57b's settings", ck.loc["attention", "pr_auc"]),
        ("attention, trial 24's settings", ck.loc["tuned attention", "pr_auc"]),
        ("attention + XGBoost, E57b's settings", ck.loc["attention + XGBoost", "pr_auc"]),
        ("attention + XGBoost, trial 24's settings", ck.loc["tuned attention + XGBoost", "pr_auc"]),
        ("XGBoost (E55)", ck.loc["E55 XGBoost", "pr_auc"]),
    ], columns=["Model", "2024 PR-AUC"])
    check["2024 PR-AUC"] = check["2024 PR-AUC"].map("{:.4f}".format)

    kinds = []
    for year in (2024, 2025):
        d = pd.read_csv(RES / f"gnn_{year}.csv").set_index("arm")
        for a in d.index:
            kinds.append((year, LABEL[a], f"{d.loc[a, 'pr_auc']:.4f}",
                          f"{pct(d.loc[a, 'vs_handmade_gain'])} ({pct(d.loc[a, 'vs_handmade_lo'])} to "
                          f"{pct(d.loc[a, 'vs_handmade_hi'])})" if pd.notna(d.loc[a, "vs_handmade_gain"]) else "",
                          ))
    kinds = pd.DataFrame(kinds, columns=["Year", "Model", "PR-AUC", "vs hand-made neighbour inputs (95% range)"])

    text = f"""# The graph networks tried

Figures and tables for E57b, E61 and E63 (details in `experiments.md`). Made by `ml/figures_networks.py` from
`ml/results/`. PR-AUC measures how well the hours that had a new outage rank ahead of those that didn't; every
score below is the mean of 3 seeds unless it says otherwise.

## 1. How a county should hear from its neighbours (E57b)

Each county's network gets messages from its linked counties. The arms differ in how it combines them: not at all
(no neighbours), their average (mean), their largest values (max-pool), a learned weighting per neighbour
(attention), or a learned on/off switch per input (gated). The reference is E57a, the same kind of network fed
hand-made neighbour summaries instead.

![Gain of each arm over hand-made neighbour inputs](figures/networks/1_neighbour_kinds.png)

{md(kinds)}

![PR-AUC by epoch](figures/networks/2_epochs.png)

## 2. Tuning the attention network (E61)

An Optuna search of {len(t)} trials (trial 0 is E57b's own settings) on 2023, trained on 2020-2022, one
seed per trial. A median rule stopped weak trials early from epoch 3. A first run (v1, {len(v1)} trials) stopped
trials after epoch 1 by mistake and was discarded.

**What was searched**

{md(space)}

**By number of message rounds** (finished trials ran to the end; stopped ones show their score when stopped)

{md(by_r)}

![Every trial](figures/networks/3_search_trials.png)

**Finished trials, best first** (seed 0)

{md(top)}

**The top 5 on three new seeds**

![Confirmation on new seeds](figures/networks/4_search_confirm.png)

{md(cf)}

**The best setting on 2024** (trained on 2020-2023)

{md(check)}

Every tuned setting fell in the same narrow band as E57b. The search's +1% on one seed shrank to +0.4% on new seeds
and became -0.8% on 2024: the usual winner's curse when picking the best of many noisy scores. E57b's settings
stay.

## 3. Without outage data, storm movement, three models (E63)

![Gains without outage data](figures/networks/5_without_outage_data.png)

The live model is attention without the four outage inputs, averaged with the live XGBoost. Held out on every 2025
decision it scored 0.1008 against 0.0975 for the live XGBoost alone (+3.3%).
"""
    DOC.write_text(text)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_kinds()
    fig_epochs()
    fig_search()
    fig_confirm()
    fig_live()
    tables()
    print(f"wrote {FIG} and {DOC}")


if __name__ == "__main__":
    main()
