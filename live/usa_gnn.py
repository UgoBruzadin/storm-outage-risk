"""One hour of the USA live forecast with the graph network averaged in (live/model_usa_gnn, E63).

Runs live/usa.py's hour (its XGBoost forecast is written under <out>/xgboost/, unchanged), then the three networks of
live/model_usa_gnn on the same inputs: each county's own inputs, and its linked counties' grid inputs at the decision
hour, read from the same rows (every grid input is one of the model's inputs, so no new feed). For each HRRR run the
chance is the mean of the three networks, averaged with the XGBoost's chance for that run; the forecast is the mean
over runs, the range the lowest and highest, as live/usa.py.

Needs onnxruntime and scikit-learn, not torch or ml/.

Writes under --out: predictions/<YYYY>/<MM>/<DD>/<HH>.parquet (p_mean, p_low, p_high, alert, and p_xgboost,
p_network: each model's own mean), latest.json, and the XGBoost's own files under xgboost/.

Usage: pixi run -e nn python -m live.usa_gnn [--hour 2026-11-20T18] [--out live/out_usa_gnn] [--store ...]
"""
import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from live import usa
from live.predict import save

HERE = Path(__file__).parent
MODEL = HERE / "model_usa_gnn"
CATEGORIES = ["month", "block_hour_utc", "spc_cat"]


class Network:
    """The exported networks and their inputs' transforms (ml/train_live_gnn.export)."""

    def __init__(self, folder=MODEL):
        import onnxruntime as ort
        self.meta = json.loads((folder / "meta.json").read_text())
        self.sessions = [ort.InferenceSession(str(folder / f"net_seed{s}.onnx"), providers=["CPUExecutionProvider"])
                         for s in self.meta["seeds"]]
        self.qt = joblib.load(folder / "quantiles.joblib")
        prep = json.loads((folder / "prep.json").read_text())
        self.numeric, self.flags, self.county, self.state = (prep["numeric"], prep["flags"], prep["county"],
                                                             prep["state"])
        g = np.load(folder / "graph.npz")
        self.regions = [str(r) for r in g["regions"]]
        self.index = {r: i for i, r in enumerate(self.regions)}
        self.nbr, self.edge = g["nbr"], g["edge"].astype(np.float32)
        grid = json.loads((folder / "grid.json").read_text())
        self.grid, self.log, self.blank = grid["grid"], set(grid["log"]), set(grid["blank"])
        self.mean, self.std = np.array(grid["mean"], np.float32), np.array(grid["std"], np.float32)

    def own(self, x):
        """nn_tabular.Prep.transform: rank -> normal numeric inputs, missing flags, category codes."""
        z = self.qt.transform(x[self.numeric].to_numpy(np.float32))
        flags = np.isnan(z[:, self.flags]).astype(np.float32)
        z = np.nan_to_num(z, nan=0.0).astype(np.float32)
        fips = x.region_fips.astype(str)
        cats = np.column_stack([
            x.month.to_numpy() - 1, x.block_hour_utc.to_numpy(),
            np.nan_to_num(x.spc_cat.to_numpy(dtype=float), nan=-1) + 1,
            fips.str[:2].map(self.state).fillna(0).to_numpy(), fips.map(self.county).fillna(0).to_numpy(),
        ]).astype(np.int64)
        return np.hstack([z, flags]), cats

    def grid_values(self, rows):
        """Every county's grid inputs at the decision hour, scaled as gnn_counties.DeviceGrid holds them: [C, F]
        (stored as float16 on disk, scaled, held as float16; NaN = missing; blanked inputs missing everywhere)."""
        raw = np.full((len(self.regions), len(self.grid)), np.nan, np.float32)
        r = rows.region_fips.astype(str).map(self.index)
        ok = r.notna().to_numpy()
        absent = [c for c in self.grid if c not in rows]          # the live rows have no outage inputs at all
        assert set(absent) <= self.blank, f"grid inputs missing from the live rows: {absent}"
        have = [c for c in self.grid if c in rows]
        raw[np.ix_(r[ok].astype(int).to_numpy(), [self.grid.index(c) for c in have])] = \
            rows.loc[ok, have].to_numpy(np.float32)
        x = raw.astype(np.float16).astype(np.float32)
        for i, c in enumerate(self.grid):
            if c in self.log:
                x[:, i] = np.log1p(np.clip(x[:, i], 0, None))
            if c in self.blank:
                x[:, i] = np.nan
        return ((x - self.mean) / self.std).astype(np.float16).astype(np.float32)

    def neighbours(self, values, fips):
        """gnn_counties.DeviceGrid.gather for one hour: [n, K, 2F + 5] and mask [n, K]."""
        reg = pd.Series(fips).astype(str).map(self.index)
        known = reg.notna().to_numpy()
        reg = reg.fillna(0).astype(int).to_numpy()
        nbr = self.nbr[reg]
        mask = (nbr >= 0) & known[:, None]
        x = values[np.clip(nbr, 0, None)]
        miss = np.isnan(x)
        x = np.concatenate([np.nan_to_num(x, nan=0.0), miss.astype(np.float32)], axis=-1) * mask[..., None]
        return np.concatenate([x, self.edge[reg]], axis=-1).astype(np.float32), mask

    def predict(self, x, values, step=4096):
        """The networks' mean chance for rows x (own inputs), with the hour's grid `values`."""
        num, cats = self.own(x)
        nb, mask = self.neighbours(values, x.region_fips.to_numpy())
        out = np.zeros(len(x))
        for s in self.sessions:
            for i in range(0, len(x), step):
                sl = slice(i, i + step)
                logit = s.run(None, {"num": num[sl], "cats": cats[sl], "nb": nb[sl], "mask": mask[sl]})[0]
                out[sl] += 1 / (1 + np.exp(-logit.astype(np.float64)))
        return out / len(self.sessions)


def xgboost_runs(rows):
    """live/usa.py's chance for each HRRR run, recomputed from its model and inputs as usa.run does (usa.py stays
    identical to tag live-usa-v1, which doesn't return them)."""
    meta = json.loads((usa.MODEL / "meta.json").read_text())
    model = XGBClassifier()
    model.load_model(usa.MODEL / "model.json")
    features = meta["features"]
    window = [c for c in features if c.startswith("win_")]
    base = [c for c in features if c not in window]
    probs = {}
    for age in meta["run_ages"]:
        cols = [f"{c}|{age}" for c in window]
        if cols[0] not in rows or rows[cols[0]].isna().all():
            continue
        x = rows[base].copy()
        x[window] = rows[cols].to_numpy()
        probs[age] = model.predict_proba(x[features].astype("float32"))[:, 1]
    return probs


def run(hour, out, store_path, keep_inputs=False):
    net = Network()
    meta = net.meta
    started = datetime.now(UTC)
    xgb_pred, rows = usa.run(hour, out / "xgboost", store_path, keep_inputs)
    xgb_probs = xgboost_runs(rows)
    window = [c for c in meta["inputs"] if c.startswith("win_")]
    base = [c for c in meta["inputs"] if c not in window]
    values = net.grid_values(rows)
    p_net, p_avg = {}, {}
    for age, p_x in xgb_probs.items():
        x = rows[["region_fips"] + [c for c in base if c != "region_fips"]].copy()
        x[window] = rows[[f"{c}|{age}" for c in window]].to_numpy()
        p_net[age] = net.predict(x, values)
        p_avg[age] = (p_net[age] + p_x) / 2
    p = np.column_stack(list(p_avg.values()))
    assert np.allclose(np.column_stack(list(xgb_probs.values())).mean(axis=1), xgb_pred.p_mean), \
        "the recomputed XGBoost chances differ from live/usa.py's"
    level = meta["alert_level"]
    pred = pd.DataFrame({
        "decision_hour": hour, "region_fips": rows.region_fips,
        "window_start": hour + pd.Timedelta(hours=meta["lead_hours"]),
        "window_end": hour + pd.Timedelta(hours=meta["lead_hours"] + 6),
        "p_mean": p.mean(axis=1), "p_low": p.min(axis=1), "p_high": p.max(axis=1), "n_runs": p.shape[1],
        "p_xgboost": xgb_pred.p_mean.to_numpy(), "p_network": np.column_stack(list(p_net.values())).mean(axis=1),
        "has_weather": rows.has_weather.to_numpy(), "has_rain_72h": rows.precip_prev_72h_mm.notna().to_numpy(),
    })
    pred["alert"] = pred.p_mean >= level
    pred["model_trained"], pred["generated_at"] = meta["trained"], started.strftime("%Y-%m-%dT%H:%M:%SZ")
    save(pred, out / "predictions" / f"{hour:%Y/%m/%d/%H}.parquet")
    latest = {
        "decision_hour": f"{hour:%Y-%m-%dT%H:%MZ}", "window": [f"{pred.window_start[0]:%Y-%m-%dT%H:%MZ}",
                                                             f"{pred.window_end[0]:%Y-%m-%dT%H:%MZ}"],
        "generated_at": pred.generated_at[0], "model_trained": meta["trained"], "alert_level": level,
        "model": "graph network + XGBoost (E63)",
        "runs_used": sorted(f"{hour - pd.Timedelta(hours=a):%Y-%m-%dT%HZ}" for a in p_avg),
        "counties": [[r.region_fips, round(float(r.p_mean), 4), round(float(r.p_low), 4), round(float(r.p_high), 4),
                      int(r.alert)] for r in pred.itertuples()],
    }
    (out / "latest.json").write_text(json.dumps(latest, separators=(",", ":")))
    print(f"{hour:%Y-%m-%d %H}Z, averaged with the network: {int(pred.alert.sum())} alerts "
          f"(XGBoost alone: {int(xgb_pred.alert.sum())}), {(datetime.now(UTC) - started).seconds} s", flush=True)
    return pred, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hour", help="decision hour, UTC (default: the current hour)")
    parser.add_argument("--out", default=str(HERE / "out_usa_gnn"))
    parser.add_argument("--store", help="the past-hours store (default: <out>/store.parquet)")
    parser.add_argument("--inputs", action="store_true", help="also save the inputs (the feed check)")
    args = parser.parse_args()
    hour = pd.Timestamp(args.hour) if args.hour else pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
    out = Path(args.out)
    run(hour, out, Path(args.store) if args.store else out / "store.parquet", args.inputs)


if __name__ == "__main__":
    main()
