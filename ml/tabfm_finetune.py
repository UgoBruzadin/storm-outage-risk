"""Fine-tuning TabICL v2 (E60) or Kumo Tabular (E62) on past outages, with and without synthetic tables mixed in
(docs/experiments.md).

TabICL as it ships (E59) reads a 20,000-row sample of the training pool and scores 14% below E55's XGBoost on the
USA in 2024. Here its weights learn from the pool itself, starting from the pretrained checkpoint.

A training step is one table
  real       CTX_ROWS context rows and QUERY_ROWS query rows (4,000 + 1,000: the most an 8 GB GPU holds), each
             POS_SHARE outages, the other rows weighted draws
             (the pool keeps 10% of the non-outage decisions at weight 10). The query rows come from one training
             year and the context from the others, so the context never holds the query's own storm, as at test
             time (a random split inside a chunk, as TabICL's built-in fine-tuner does, lets it copy neighbouring
             counties' labels from the same hour). Each table goes through N_VARIANTS of TabICL's own
             preprocessing variants (normalisation, column and class shuffles), as its fine-tuner does.
  synthetic  with chance --synth, a table from TabICL's own pretraining generator (mix_scm, 2 classes, up to 110
             inputs), fed raw as in pretraining. It keeps the general skill one dataset could wear away.
  loss       cross-entropy on the query rows; AdamW, LR, 10% warm-up then cosine, gradient clip 1, fp16. The
             column embedder stays frozen (FREEZE): training it too needs about 15 GB

  select  weights learn from 2020-2022. Every EVAL_EVERY steps: weighted PR-AUC on a fixed VAL_FRAC uniform draw of
          2023's pool rows, read with a 20,000-row context from 2020-2022. The best step is kept; stop after
          PATIENCE checks without a gain, at most MAX_STEPS. Writes the checkpoint and its best step.
  test    weights learn from 2020-2024 for the median best step of the arm's select seeds, no early stopping.

The checkpoints load with TabICLClassifier(model_path=...) and are scored by ml/tabfm.py (arms "TabICL fine-tuned,
...") on E59's rows, so the 2024 choice and the 2025 test use the same harness and rule.

--model kumo (E62): the same steps, tables and synthetic tables (TabICL's generator: Kumo's own pretraining prior
isn't published) for Kumo Tabular "small" (27M weights). Its row embedding (1.7M weights, but every cell passes
through it) stays frozen: a 4,000 + 1,000-row table then takes 2.4 GB instead of about 28. Kumo reads raw inputs
(missing values included) and gives chances, so the loss is the log of the true class's chance. Validation and
scoring read E58's shipped context (50,000 rows, 2% outages), so only the weights differ from E58's arm.

Usage: STORM_ROOT=<main checkout> pixi run -e tabfm python -m ml.tabfm_finetune select|test --synth 0.25 --seed 0
       ... --model kumo   (E62)
       ... --smoke   (a few steps on the GPU: speed and memory, nothing saved)
Checkpoints: <STORM_ROOT>/data/cache/kumo/usa/tabfm/finetune/[kumo_]<stage>_synth<pct>_seed<seed>.ckpt (+ .json)
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score

from ml import kumo_tabular as kt

CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
CTX_ROWS, QUERY_ROWS, POS_SHARE = 4_000, 1_000, 0.10   # the largest table that fits an 8 GB RTX 3070 (7.2 GB)
N_VARIANTS = 1
LR, WEIGHT_DECAY, WARMUP = 1e-5, 0.01, 0.1
EVAL_EVERY, PATIENCE, MAX_STEPS = 250, 4, 4_000
VAL_FRAC, VAL_CONTEXT = 0.03, 20_000
SYNTH = dict(prior_type="mix_scm", max_classes=2, min_features=10, max_features=110, min_seq_len=2_000,
             max_seq_len=5_000, log_seq_len=True, min_train_size=0.5, max_train_size=0.9)
FREEZE = ["col"]                                   # TabICL blocks kept frozen: col, row, icl. Training the
                                                   # column embedder too needs 15 GB at these table sizes
BLOCKS = {"col": "col_embedder", "row": "row_interactor", "icl": "icl_predictor"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
YEARS = {"select": [2020, 2021, 2022], "test": [2020, 2021, 2022, 2023, 2024]}
MODEL = "tabicl"                                   # --model
KUMO_SIZE, KUMO_FREEZE = "small", ["row_embedding"]


def out_dir():
    d = kt.out_dir() / "tabfm" / "finetune"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_path(stage, synth, seed, model=None):
    prefix = "" if (model or MODEL) == "tabicl" else f"{model or MODEL}_"
    return out_dir() / f"{prefix}{stage}_synth{round(100 * synth)}_seed{seed}.ckpt"


# ---------- the real tables ----------

class Pool:
    """The training pool as arrays, with each year's outages and weighted non-outages ready to draw from."""

    def __init__(self, years):
        # select: E58's 2020-2023 pool (its 2023 rows are the validation set); test: the 2020-2024 pool
        pool = kt.train_pool(list(range(2020, max(years[-1], 2023) + 1)))
        self.x = pool[kt.features()].to_numpy(np.float32)
        self.y = pool.y.to_numpy().astype(np.int64)
        self.w = pool.weight.to_numpy(np.float64)
        self.year = pool.block_start.dt.year.to_numpy()
        self.years = years
        self.pos, self.neg_cum, self.neg = {}, {}, {}
        for yr in set(self.year):
            at = self.year == yr
            self.pos[yr] = np.flatnonzero(at & (self.y == 1))
            self.neg[yr] = np.flatnonzero(at & (self.y == 0))
            self.neg_cum[yr] = np.cumsum(self.w[self.neg[yr]])
        print(f"pool: {len(self.y):,} rows, years {sorted(set(self.year))}", flush=True)

    def draw(self, years, rows, rng, pos_share=POS_SHARE):
        """rows from `years`: pos_share outages, the rest drawn by weight (with replacement: the pools are
        millions of rows, so repeats are rare)."""
        n_pos = int(round(pos_share * rows))
        pos = np.concatenate([self.pos[y] for y in years])
        neg_parts, sizes = [], rng.multinomial(rows - n_pos, self._year_shares(years))
        for y, n in zip(years, sizes, strict=True):
            u = rng.random(n) * self.neg_cum[y][-1]
            neg_parts.append(self.neg[y][np.searchsorted(self.neg_cum[y], u)])
        idx = np.r_[rng.choice(pos, n_pos, replace=False), np.concatenate(neg_parts)]
        return idx[rng.permutation(len(idx))]

    def _year_shares(self, years):
        w = np.array([self.neg_cum[y][-1] for y in years])
        return w / w.sum()


def real_table(pool, rng, variant_seed):
    """One training table: query rows from one year, context from the other training years, preprocessed into
    N_VARIANTS views by TabICL's own ensemble generator (as tabicl._finetune.data._build_meta_batch)."""
    from tabicl._sklearn.preprocessing import EnsembleGenerator
    q_year = int(rng.choice(pool.years))
    c_years = [y for y in pool.years if y != q_year]
    ci, qi = pool.draw(c_years, CTX_ROWS, rng), pool.draw([q_year], QUERY_ROWS, rng)
    xc, yc, xq, yq = pool.x[ci], pool.y[ci], pool.x[qi], pool.y[qi]
    imp = SimpleImputer(keep_empty_features=True).fit(xc)       # TabICLClassifier.fit does the same for arrays
    xc, xq = imp.transform(xc), imp.transform(xq)
    gen =EnsembleGenerator(classification=True, n_estimators=N_VARIANTS, norm_methods=None,
                            feat_shuffle_method="latin", class_shuffle_method="shift", outlier_threshold=4.0,
                            random_state=variant_seed)
    gen.fit(xc, yc)
    xs, ys, yqs = [], [], []
    for norm, (xv, yv) in gen.transform(xq, mode="both").items():
        xs.append(xv)
        ys.append(yv)
        for _shuffle, pattern in gen.ensemble_configs_[norm]:
            yqs.append(np.asarray(pattern)[yq] if pattern is not None else yq)
    x = torch.from_numpy(np.concatenate(xs)).float()
    return x, torch.from_numpy(np.concatenate(ys)).float(), torch.from_numpy(np.stack(yqs)).long()


def raw_table(pool, rng):
    """Kumo's training table: the same draw as real_table, raw (Kumo preprocesses inside its forward pass)."""
    q_year = int(rng.choice(pool.years))
    ci = pool.draw([y for y in pool.years if y != q_year], CTX_ROWS, rng)
    qi = pool.draw([q_year], QUERY_ROWS, rng)
    return pool.x[ci], pool.y[ci], pool.x[qi], pool.y[qi]


# ---------- the synthetic tables ----------

def synthetic_tables(seed):
    from tabicl.prior import PriorDataset
    torch.manual_seed(seed)
    np.random.seed(seed)
    prior = PriorDataset(batch_size=N_VARIANTS, batch_size_per_gp=N_VARIANTS, n_jobs=1, **SYNTH)
    for x, y, d, seq_len, train_size in prior:
        x = x.to_padded_tensor(0.0) if x.is_nested else x
        y = y.to_padded_tensor(0.0) if y.is_nested else y
        n, t = int(seq_len[0]), int(train_size[0])
        x, y = x[:, :n, :int(d.max())], y[:, :n]
        yield x.float(), y[:, :t].float(), y[:, t:].long()


# ---------- Kumo Tabular (E62) ----------

def kumo_load(path=None):
    import sdm
    m = sdm.models.KumoTabular(task="classification", size=KUMO_SIZE, device=DEVICE)
    if path is not None:
        m.load_state_dict(torch.load(path, map_location=DEVICE)["state_dict"])
    return m


def kumo_loss(m, xc, yc, xq, yq):
    """Mean -log(chance of the true class) on the query rows; None if a query class isn't in the context."""
    import sdm
    t = kt.to_table(xc, yc)
    out = m(t.drop_columns("target"), t[:, "target"], kt.to_table(xq), num_estimators=1)
    cols = list(out.columns["numerical"] if isinstance(out.columns, dict) else out.columns[sdm.Stype.numerical])
    pos = {int(c): i for i, c in enumerate(cols)}
    if any(int(c) not in pos for c in np.unique(yq)):
        return None
    idx = torch.as_tensor([pos[int(c)] for c in yq], device=DEVICE)
    p = out.numerical.float().reshape(len(yq), -1).gather(1, idx[:, None]).squeeze(1)
    return -p.clamp(min=1e-6).log().mean()


def kumo_validate(m, pool, val, seed):
    """Weighted PR-AUC on the fixed 2023 draw, read with E58's shipped context drawn from the training years."""
    import sdm
    m.eval()
    rng = np.random.default_rng(10_000 + seed)
    ci = pool.draw(pool.years, kt.CONTEXT, rng, pos_share=0.02)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    p = []
    with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        t = kt.to_table(pool.x[ci], pool.y[ci])
        m.fit(x=t.drop_columns("target"), y=t[:, "target"], num_estimators=1, generator=gen)
        for i in range(0, len(val), kt.QUERY_BATCH):
            o = m.predict(kt.to_table(pool.x[val[i:i + kt.QUERY_BATCH]]))
            j = list(o.columns["numerical"] if isinstance(o.columns, dict) else
                     o.columns[sdm.Stype.numerical]).index("1")
            p.append(o.numerical[:, j].float().cpu().numpy())
    m.clear()
    m.train()
    return float(average_precision_score(pool.y[val], np.concatenate(p), sample_weight=pool.w[val]))


# ---------- the model ----------

def load(model_path=None):
    """The pretrained (or a fine-tuned) TabICL module and its config, through the sklearn loader."""
    from tabicl import TabICLClassifier
    loader = TabICLClassifier(checkpoint_version=CHECKPOINT, model_path=model_path, device=DEVICE)
    loader._resolve_device()
    loader._load_model()
    return loader.model_.to(DEVICE), loader.model_config_


def save(model, config, path, step, extra):
    torch.save({"config": config, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "curr_step": step}, path)
    path.with_suffix(".json").write_text(json.dumps({"step": step} | extra, indent=1))


def step_loss(model, x, y_ctx, y_qry):
    logits = model(x.to(DEVICE), y_ctx.to(DEVICE))              # (variants, query rows, max classes)
    return F.cross_entropy(logits[..., :2].reshape(-1, 2), y_qry.to(DEVICE).reshape(-1))


def validate(model, config, pool, val, seed):
    """Weighted PR-AUC on the fixed 2023 draw, read with a VAL_CONTEXT-row context from the training years."""
    from tabicl import TabICLClassifier
    model.eval()
    inner = TabICLClassifier(n_estimators=N_VARIANTS, checkpoint_version=CHECKPOINT, device=DEVICE,
                             random_state=seed)
    inner.model_, inner.model_config_, inner.model_path_ = model, config, None
    inner._load_model = lambda: None
    ci = pool.draw(pool.years, VAL_CONTEXT, np.random.default_rng(10_000 + seed))
    with torch.no_grad():
        inner.fit(pool.x[ci], pool.y[ci])
        p = np.concatenate([inner.predict_proba(pool.x[val[i:i + 50_000]])[:, 1]
                            for i in range(0, len(val), 50_000)])
    model.train()
    return float(average_precision_score(pool.y[val], p, sample_weight=pool.w[val]))


def run(stage, synth, seed, smoke):
    rng = np.random.default_rng(seed)
    years = YEARS[stage]
    pool = Pool(years)
    if stage == "select":
        val_all = np.flatnonzero(pool.year == 2023)
        val = np.sort(np.random.default_rng(2023).choice(val_all, int(VAL_FRAC * len(val_all)), replace=False))
        steps = 8 if smoke else MAX_STEPS
    else:
        picked = [json.loads(ckpt_path("select", synth, s).with_suffix(".json").read_text())["step"]
                  for s in kt.SEEDS]
        steps = 8 if smoke else int(np.median(picked))
        print(f"test: {steps} steps (select seeds' best steps {picked})", flush=True)

    if MODEL == "kumo":
        model, config = kumo_load(), None
        model.train()
        for b in KUMO_FREEZE:
            getattr(model.models["classification"], b).requires_grad_(False)
        def check():
            return kumo_validate(model, pool, val, seed)
    else:
        model, config = load()
        model.train()
        for b in FREEZE:
            getattr(model, BLOCKS[b]).requires_grad_(False)
        def check():
            return validate(model, config, pool, val, seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    warm = max(1, int(WARMUP * steps))
    def lr_scale(s):
        return (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    synthetic = synthetic_tables(seed) if synth > 0 else None

    best, best_step, waited, t0, losses = -1.0, 0, 0, time.time(), {"real": [], "synthetic": []}
    if stage == "select" and not smoke:
        best = check()
        print(f"step 0 (pretrained): val PR-AUC {best:.4f}", flush=True)
    torch.cuda.reset_peak_memory_stats() if DEVICE.type == "cuda" else None
    for step in range(1, steps + 1):
        kind = "synthetic" if synthetic is not None and rng.random() < synth else "real"
        tg = time.time()
        if MODEL == "kumo":
            if kind == "synthetic":
                x, y_ctx, y_qry = next(synthetic)
                t = y_ctx.shape[1]
                table = (x[0, :t].numpy(), y_ctx[0].long().numpy(), x[0, t:].numpy(), y_qry[0].numpy())
            else:
                table = raw_table(pool, rng)
            shape = (len(table[0]) + len(table[2]), table[0].shape[1])
        else:
            x, y_ctx, y_qry = (next(synthetic) if kind == "synthetic"
                               else real_table(pool, rng, seed * 100_000 + step))
            shape = tuple(x.shape)
        t_data = time.time() - tg
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            loss = kumo_loss(model, *table) if MODEL == "kumo" else step_loss(model, x, y_ctx, y_qry)
        if loss is None:
            print(f"step {step}: {kind} table's query has a class its context lacks, skipped", flush=True)
            continue
        if not torch.isfinite(loss):
            print(f"step {step}: {kind} loss not finite, skipped", flush=True)
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses[kind].append(float(loss.detach()))
        if smoke:
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE.type == "cuda" else 0
            print(f"step {step} {kind}: loss {float(loss):.4f}, table {shape}, data {t_data:.1f}s, "
                  f"total {time.time() - t0:.1f}s, GPU peak {peak:.2f} GB", flush=True)
            continue
        if stage == "select" and step % EVAL_EVERY == 0:
            score = check()
            mean = {k: round(float(np.mean(v[-EVAL_EVERY:])), 4) if v else None for k, v in losses.items()}
            print(f"step {step}: loss {mean}, val PR-AUC {score:.4f} (best {best:.4f} at {best_step}), "
                  f"{time.time() - t0:.0f}s", flush=True)
            if score > best:
                best, best_step, waited = score, step, 0
                save(model, config, ckpt_path(stage, synth, seed), step, {"val_pr_auc": best, "synth": synth})
            else:
                waited += 1
                if waited >= PATIENCE:
                    break
    if smoke:
        return
    if stage == "select" and best_step == 0:
        save(model, config, ckpt_path(stage, synth, seed), 0, {"val_pr_auc": best, "synth": synth,
                                                               "note": "no step beat the pretrained weights"})
    if stage == "test":
        save(model, config, ckpt_path(stage, synth, seed), steps, {"synth": synth})
    print(f"done in {time.time() - t0:.0f}s: {ckpt_path(stage, synth, seed)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "test"])
    p.add_argument("--synth", type=float, required=True, help="chance a step uses a synthetic table")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", choices=["tabicl", "kumo"], default="tabicl", help="kumo: E62")
    p.add_argument("--smoke", action="store_true", help="8 steps: speed and GPU memory, nothing saved")
    p.add_argument("--rows", type=int, nargs=2, metavar=("CTX", "QUERY"), help="table size (smoke checks)")
    p.add_argument("--variants", type=int, help="preprocessing variants per table (smoke checks)")
    p.add_argument("--freeze", nargs="*", default=None, choices=["col", "row", "icl"],
                   help="TabICL blocks kept frozen (no gradients or stored activations)")
    a = p.parse_args()
    global CTX_ROWS, QUERY_ROWS, N_VARIANTS, FREEZE, MODEL
    MODEL = a.model
    if a.rows:
        CTX_ROWS, QUERY_ROWS = a.rows
        SYNTH["max_seq_len"] = sum(a.rows)
        SYNTH["min_seq_len"] = min(SYNTH["min_seq_len"], sum(a.rows))
    N_VARIANTS = a.variants or N_VARIANTS
    FREEZE = FREEZE if a.freeze is None else a.freeze
    frozen = KUMO_FREEZE if MODEL == "kumo" else (FREEZE or "none")
    print(f"{MODEL}: tables {CTX_ROWS:,} + {QUERY_ROWS:,} rows, {N_VARIANTS} variant(s), frozen {frozen}", flush=True)
    print(f"device {DEVICE}; {a.stage}, synthetic {a.synth:.0%}, seed {a.seed}", flush=True)
    run(a.stage, a.synth, a.seed, a.smoke)


if __name__ == "__main__":
    main()
