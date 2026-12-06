# Live forecast

Every hour, the chance of a new outage (≥ 5% of a county's customers, after a day with none) in each Missouri and
Illinois county, in the 6 hours starting 2 hours later. Experimental research forecast: not from any utility or the
National Weather Service; don't use it for safety decisions.

## The model

The headline model without live outage data (docs/experiments.md, E43: 2.2× warnings + outlook on 2025, against
2.4× with outage data), trained on 2020–2025 by `ml/train_live.py` and frozen in `model/`. It is fed the five HRRR
runs issued 2–6 hours before each decision; the forecast is their mean and the range their lowest and highest.

## The feeds

The same sources as the training data, read as they are issued (`sources.py`):

| Input | Source |
|---|---|
| Weather in the past 6 hours, own county and neighbours | HRRR via Open-Meteo (identical values to the archive training used) |
| NWS warnings in force | Iowa Environmental Mesonet |
| SPC Day 1 outlook | Iowa Environmental Mesonet |
| Weather in the window ahead | HRRR runs as issued, hrrrzarr archive on AWS |
| County size, housing, tree canopy, neighbours | `static/`, exported once from the warehouse (`static.py`) |

## Same inputs as training

`features.py` rewrites the warehouse's SQL for these inputs in pandas. `parity.py` feeds it the warehouse's own raw
files and compares every input with the training table on 56 hours of 2025 (12,096 county-hours, including the
four worst storm days): all 39 identical.

## Run it

    pixi run python -m live.predict              # the current hour; writes live/out/
    pixi run python -m live.parity               # needs the warehouse
    pixi run python -m ml.train_live             # retrain (changes the frozen model)

## Lower 48, averaged with the graph network

`usa_gnn.py` runs the lower-48 hour of `usa.py`, unchanged, and writes it under `<out>/xgboost/`. It then averages
that hour's XGBoost chance with the chance from a graph network. The network reads each county's own inputs and its
linked counties' weather, warnings and outlook (docs/experiments.md, E63). Neither model uses outage data. The
network's inputs are a subset of the XGBoost's, so the job needs no new feed.

- **Model:** `model_usa_gnn/` holds three networks (seeds 0–2) trained on 2020–2025 by `ml/train_live_gnn.py`,
  exported to ONNX. The job needs onnxruntime and scikit-learn, not torch.
- **Held-out score:** trained on 2020–2024 and scored on every 2025 decision (25.3 million county-hours), the
  average reached a PR-AUC of 0.1008 against 0.0975 for the live XGBoost alone: +3.3% (95% storm-day range +1.8
  to +4.9%). That is 4.7× warnings + outlook. E57b had already scored 2025, so this is a second look at that year.
- **Alerts:** the top 0.75% of those held-out 2025 chances, at or above 0.0962.
- **Same chances as training:** `parity_usa_gnn.py` compares the live code's chances with the training code's on
  2,159 county-hours of 2025 (four busy hours, two quiet). The largest difference is 4×10⁻⁷.
- **Not the blind test:** the frozen live-usa-v1 job runs `usa.py` alone. This model is a separate candidate.

    pixi run -e nn python -m live.usa_gnn                  # the current hour; writes live/out_usa_gnn/
    pixi run -e nn python -m live.parity_usa_gnn           # needs the warehouse and torch
    pixi run -e nn python -m ml.train_live_gnn heldout     # the 2025 score and alert level
    pixi run -e nn python -m ml.train_live_gnn final       # retrain on 2020-2025 (changes model_usa_gnn/)
