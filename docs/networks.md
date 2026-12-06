# The graph networks tried

Figures and tables for E57b, E61 and E63 (details in `experiments.md`). Made by `ml/figures_networks.py` from
`ml/results/`. PR-AUC measures how well the hours that had a new outage rank ahead of those that didn't; every
score below is the mean of 3 seeds unless it says otherwise.

## 1. How a county should hear from its neighbours (E57b)

Each county's network gets messages from its linked counties. The arms differ in how it combines them: not at all
(no neighbours), their average (mean), their largest values (max-pool), a learned weighting per neighbour
(attention), or a learned on/off switch per input (gated). The reference is E57a, the same kind of network fed
hand-made neighbour summaries instead.

![Gain of each arm over hand-made neighbour inputs](figures/networks/1_neighbour_kinds.png)

| Year | Model | PR-AUC | vs hand-made neighbour inputs (95% range) |
|---|---|---|---|
| 2024 | no neighbours | 0.1149 | +0.2% (-0.6% to +1.1%) |
| 2024 | mean of neighbours | 0.1157 | +0.9% (-0.2% to +2.4%) |
| 2024 | max-pool | 0.1163 | +1.4% (+0.4% to +3.0%) |
| 2024 | attention | 0.1165 | +1.6% (+0.8% to +2.8%) |
| 2024 | gated | 0.1160 | +1.2% (-0.0% to +3.0%) |
| 2024 | attention + XGBoost average | 0.1196 | +4.4% (+3.2% to +6.1%) |
| 2024 | hand-made neighbour inputs (E57a) | 0.1146 |  |
| 2024 | XGBoost (E55) | 0.1156 | +0.8% (-0.9% to +3.1%) |
| 2025 | no neighbours | 0.0974 | +1.1% (-0.5% to +2.8%) |
| 2025 | max-pool | 0.1008 | +4.7% (+2.6% to +6.9%) |
| 2025 | attention | 0.1006 | +4.5% (+2.3% to +6.7%) |
| 2025 | attention + XGBoost average | 0.1047 | +8.8% (+6.3% to +11.7%) |
| 2025 | hand-made neighbour inputs (E57a) | 0.0963 |  |
| 2025 | XGBoost (E55) | 0.1030 | +6.9% (+4.0% to +10.7%) |

![PR-AUC by epoch](figures/networks/2_epochs.png)

## 2. Tuning the attention network (E61)

An Optuna search of 43 trials (trial 0 is E57b's own settings) on 2023, trained on 2020-2022, one
seed per trial. A median rule stopped weak trials early from epoch 3. A first run (v1, 43 trials) stopped
trials after epoch 1 by mistake and was discarded.

**What was searched**

| Setting | Range searched | E57b (kept) |
|---|---|---|
| learning rate | 0.0002 to 0.005 (log scale) | 0.001 |
| weight decay | 0.000001 to 0.01 (log scale) | 0.0001 |
| dropout | 0 to 0.4 | 0.2 |
| county drop (share of counties' IDs hidden) | 0 to 0.3 | 0.1 |
| batch size | 2,048 / 4,096 / 8,192 / 16,384 | 8,192 |
| layer widths | 256-128-64 / 512-256-128 / 1024-512-256 | 512-256-128 |
| message size (d) | 32 / 64 / 128 | 64 |
| attention heads | 2 / 4 / 8 | 4 |
| message rounds | 1 / 2 / 3 | 1 |
| neighbours per county | 16 (1 round), 8 or 16 (2 rounds), 4 (3 rounds) | 16 |
| epochs | 4 / 6 / 8 | 6 |

**By number of message rounds** (finished trials ran to the end; stopped ones show their score when stopped)

| Rounds | Trials | Count | Best 2023 PR-AUC | Median |
|---|---|---|---|---|
| 1 | finished | 10 | 0.1307 | 0.1298 |
| 1 | stopped early | 21 | 0.1277 | 0.1264 |
| 2 | finished | 1 | 0.1291 | 0.1291 |
| 2 | stopped early | 5 | 0.1257 | 0.1255 |
| 3 | finished | 2 | 0.1253 | 0.1239 |
| 3 | stopped early | 4 | 0.1270 | 0.1254 |

![Every trial](figures/networks/3_search_trials.png)

**Finished trials, best first** (seed 0)

| Trial | 2023 PR-AUC | Rounds | LR | Weight decay | Dropout | County drop | Batch | Width | d | Heads | Epochs | Best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 38 | 0.1307 | 1 | 0.00052 | 4.2e-03 | 0.32 | 0.1 | 16384 | 1024-512-256 | 128 | 4 | 8 | 6 |
| 28 | 0.1306 | 1 | 0.00073 | 4.5e-04 | 0.32 | 0.01 | 16384 | 1024-512-256 | 128 | 4 | 8 | 6 |
| 24 | 0.1304 | 1 | 0.00056 | 1.2e-04 | 0.39 | 0.03 | 16384 | 1024-512-256 | 128 | 4 | 8 | 6 |
| 33 | 0.1303 | 1 | 0.00087 | 9.9e-04 | 0.37 | 0.07 | 16384 | 1024-512-256 | 128 | 4 | 8 | 6 |
| 20 | 0.1303 | 1 | 0.00079 | 5.3e-04 | 0.35 | 0.0 | 16384 | 1024-512-256 | 128 | 4 | 8 | 6 |
| 9 | 0.1293 | 1 | 0.00089 | 2.2e-05 | 0.31 | 0.06 | 8192 | 256-128-64 | 64 | 8 | 8 | 6 |
| 10 | 0.1293 | 1 | 0.00030 | 1.9e-04 | 0.32 | 0.03 | 16384 | 1024-512-256 | 128 | 2 | 8 | 6 |
| 0 (E57b) | 0.1291 | 1 | 0.00100 | 1.0e-04 | 0.2 | 0.1 | 8192 | 512-256-128 | 64 | 4 | 6 | 5 |
| 2 | 0.1291 | 2 | 0.00354 | 6.2e-03 | 0.15 | 0.19 | 16384 | 256-128-64 | 128 | 2 | 4 | 4 |
| 5 | 0.1285 | 1 | 0.00022 | 1.8e-04 | 0.15 | 0.08 | 2048 | 512-256-128 | 64 | 4 | 4 | 4 |
| 1 | 0.1253 | 3 | 0.00044 | 8.5e-06 | 0.12 | 0.1 | 4096 | 1024-512-256 | 128 | 2 | 4 | 4 |
| 4 | 0.1253 | 1 | 0.00138 | 1.1e-05 | 0.07 | 0.08 | 2048 | 512-256-128 | 128 | 4 | 8 | 2 |
| 6 | 0.1225 | 3 | 0.00022 | 2.2e-05 | 0.11 | 0.15 | 16384 | 256-128-64 | 64 | 4 | 4 | 4 |

**The top 5 on three new seeds**

![Confirmation on new seeds](figures/networks/4_search_confirm.png)

| Setting | 2023 PR-AUC (3 new seeds) | Seed range | vs E57b | LR | Dropout | Batch | Width | d | Epochs |
|---|---|---|---|---|---|---|---|---|---|
| trial 24 | 0.1296 | 0.1294-0.1298 | +0.4% | 0.00056 | 0.39 | 16384 | 1024-512-256 | 128 | 8 |
| trial 38 | 0.1294 | 0.1291-0.1297 | +0.2% | 0.00052 | 0.32 | 16384 | 1024-512-256 | 128 | 8 |
| trial 33 | 0.1291 | 0.1287-0.1293 | +0.0% | 0.00087 | 0.37 | 16384 | 1024-512-256 | 128 | 8 |
| E57b | 0.1291 | 0.1279-0.1299 | +0.0% | 0.00100 | 0.2 | 8192 | 512-256-128 | 64 | 6 |
| trial 28 | 0.1289 | 0.1287-0.1292 | -0.1% | 0.00073 | 0.32 | 16384 | 1024-512-256 | 128 | 8 |
| trial 20 | 0.1289 | 0.1286-0.1292 | -0.2% | 0.00079 | 0.35 | 16384 | 1024-512-256 | 128 | 8 |

**The best setting on 2024** (trained on 2020-2023)

| Model | 2024 PR-AUC |
|---|---|
| attention, E57b's settings | 0.1165 |
| attention, trial 24's settings | 0.1156 |
| attention + XGBoost, E57b's settings | 0.1196 |
| attention + XGBoost, trial 24's settings | 0.1192 |
| XGBoost (E55) | 0.1156 |

Every tuned setting fell in the same narrow band as E57b. The search's +1% on one seed shrank to +0.4% on new seeds
and became -0.8% on 2024: the usual winner's curse when picking the best of many noisy scores. E57b's settings
stay.

## 3. Without outage data, storm movement, three models (E63)

![Gains without outage data](figures/networks/5_without_outage_data.png)

The live model is attention without the four outage inputs, averaged with the live XGBoost. Held out on every 2025
decision it scored 0.1008 against 0.0975 for the live XGBoost alone (+3.3%).
