"""Fine-tuning TabICL v2 on past outages, with and without its own synthetic tables mixed in (docs/experiments.md, E60).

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

Usage: STORM_ROOT=<main checkout> pixi run -e tabfm python -m ml.tabfm_finetune select|test --synth 0.25 --seed 0
       ... --smoke   (a few steps on the GPU: speed and memory, nothing saved)
Checkpoints: <STORM_ROOT>/data/cache/kumo/usa/tabfm/finetune/<stage>_synth<pct>_seed<seed>.ckpt (+ .json)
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


def out_dir():
    d = kt.out_dir() / "tabfm" / "finetune"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_path(stage, synth, seed):
    return out_dir() / f"{stage}_synth{round(100 * synth)}_seed{seed}.ckpt"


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

    def draw(self, years, rows, rng):
        """rows from `years`: POS_SHARE outages, the rest drawn by weight (with replacement: the pools are
        millions of rows, so repeats are rare)."""
        n_pos = int(round(POS_SHARE * rows))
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

    model, config = load()
    model.train()
    for b in FREEZE:
        getattr(model, BLOCKS[b]).requires_grad_(False)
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
        best = validate(model, config, pool, val, seed)
        print(f"step 0 (pretrained): val PR-AUC {best:.4f}", flush=True)
    torch.cuda.reset_peak_memory_stats() if DEVICE.type == "cuda" else None
    for step in range(1, steps + 1):
        kind = "synthetic" if synthetic is not None and rng.random() < synth else "real"
        tg = time.time()
        x, y_ctx, y_qry = next(synthetic) if kind == "synthetic" else real_table(pool, rng, seed * 100_000 + step)
        t_data = time.time() - tg
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            loss = step_loss(model, x, y_ctx, y_qry)
        if not torch.isfinite(loss):
            print(f"step {step}: {kind} loss not finite, skipped", flush=True)
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses[kind].append(float(loss))
        if smoke:
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE.type == "cuda" else 0
            print(f"step {step} {kind}: loss {float(loss):.4f}, table {tuple(x.shape)}, data {t_data:.1f}s, "
                  f"total {time.time() - t0:.1f}s, GPU peak {peak:.2f} GB", flush=True)
            continue
        if stage == "select" and step % EVAL_EVERY == 0:
            score = validate(model, config, pool, val, seed)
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
    p.add_argument("--smoke", action="store_true", help="8 steps: speed and GPU memory, nothing saved")
    p.add_argument("--rows", type=int, nargs=2, metavar=("CTX", "QUERY"), help="table size (smoke checks)")
    p.add_argument("--variants", type=int, help="preprocessing variants per table (smoke checks)")
    p.add_argument("--freeze", nargs="*", default=None, choices=["col", "row", "icl"],
                   help="TabICL blocks kept frozen (no gradients or stored activations)")
    a = p.parse_args()
    global CTX_ROWS, QUERY_ROWS, N_VARIANTS, FREEZE
    if a.rows:
        CTX_ROWS, QUERY_ROWS = a.rows
        SYNTH["max_seq_len"] = sum(a.rows)
        SYNTH["min_seq_len"] = min(SYNTH["min_seq_len"], sum(a.rows))
    N_VARIANTS = a.variants or N_VARIANTS
    FREEZE = FREEZE if a.freeze is None else a.freeze
    print(f"tables {CTX_ROWS:,} + {QUERY_ROWS:,} rows, {N_VARIANTS} variant(s), frozen {FREEZE or 'none'}", flush=True)
    print(f"device {DEVICE}; {a.stage}, synthetic {a.synth:.0%}, seed {a.seed}", flush=True)
    run(a.stage, a.synth, a.seed, a.smoke)


if __name__ == "__main__":
    main()
