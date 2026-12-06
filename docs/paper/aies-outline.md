# Paper outline: AMS *Artificial Intelligence for the Earth Systems* (AIES)

Draft structure, December 2026. Each section lists the claim it makes, the evidence behind it (experiment and
results file), and what is still missing. Check the AIES author guide before writing: AMS journals ask for a
Significance Statement and a Data Availability Statement, and set limits on abstract length.

## Working title

**Which counties will lose power in the next few hours? An hourly, public-data forecast of new storm outages for the
lower 48**

Alternative: *Forecasting the onset of storm power outages hourly for every U.S. county, two hours ahead, with an
honest test year and a blind live test*

## The one point

Using only public data known at the decision hour, one model ranks the county-hours followed by a new outage
(≥ 5% of customers, after a day with none) about 4.7 times better than NWS warnings + the SPC outlook. On 2025,
a year it never trained on, it scores 0.102 PR-AUC against 0.022. A version without live outage data keeps 96% of
that, and runs live, frozen, for a blind 2026 test.

## Why AIES

AIES publishes machine learning on Earth-system data and values careful evaluation against operational baselines.
This paper's strengths are evaluation: forecasts as issued, a look-ahead audit, one-shot test years, storm-day
uncertainty, a preregistered blind test. Its weakness for an ML venue is that the model is XGBoost. Lead with the
problem and the evaluation, and present the graph-network and foundation-model results as a fair comparison, not
as the contribution.

---

## Front matter

- **Significance Statement** (plain language, for non-specialists): utilities stage crews before storms but
  forecasts say when weather comes, not where power fails; this forecast says which counties, every hour, from
  public data; it beats official warnings by a wide margin and is being tested live.
- **Abstract:** problem, data, design (hourly decisions, 2 h lead, 6 h window), the 2025 result with its range,
  the live version, the blind test.
- **Data Availability Statement:** EAGLE-I (DOE/ORNL), HRRR (NOAA via AWS and the Utah archive), IEM (NWS warnings,
  SPC outlooks), Census, NLCD canopy, TIGER roads, soil and flood layers. Code and derived tables archived with a
  DOI (Zenodo) at a tagged release.

## 1. Introduction

- **Claim:** pre-storm crew staging needs a *where* forecast at county scale, hours ahead; none exists from public
  data for the whole country.
- **Gap (to verify with a literature search):** most outage prediction covers one utility's territory, mostly
  hurricanes, and predicts counts with private utility data (UConn/Eversource OPM: Cerrai et al. 2019, Watson et al.
  2020, Taylor et al. 2023; Guikema, Nateghi, Han et al. 2009). This one is national, hourly, public, for everyday
  convective and winter storms, and predicts *onset*, not totals.
- **Contributions** (4 bullets): the forecast and its national scale; the evaluation design; the live blind test;
  what didn't help (networks alone, foundation models, many inputs) as a guide to others.
- **Missing:** a proper literature search. "First national hourly onset forecast" is a guess until checked.

## 2. The forecasting problem

- **2.1 The decision.** Every hour, every county: P(new outage ≥ 5% of customers in the 6 hours starting 2 hours
  later). Why 2 hours (crew travel), why 6 hours, why onset (an outage underway is not a forecast).
- **2.2 What the model may know.** The table of inputs "as of the decision" (writeup § question).
- **2.3 The label.** EAGLE-I county snapshots, the 5% threshold, the 24-hour rule for "new", one outage = up to six
  positive decisions (pitfall 15). Sensitivity: other sizes (E34), the fresh definition (E25-E26).
- **Figure 1:** a storm day as the forecast saw it, map of chances and of the outages that followed.

## 3. Data

- **3.1 Outages:** EAGLE-I 2018-2025; coverage gaps and how they are handled (E13, E48: 419 of 3,089 counties barely
  covered); history drift (pitfall 16).
- **3.2 Weather:** HRRR analyses for the past 6 h; HRRR forecast runs as issued, 2-6 h old (E19, E21, E36); one
  point per county.
- **3.3 Official forecasts:** NWS warnings and SPC Day 1 outlook (IEM).
- **3.4 Place:** canopy, roads and canopy along them (E49), homes, soil, flood zones, utility, location (E47).
- **3.5 The table:** dbt on DuckDB, 162 million county-hours, 61 tests; sampling of quiet hours with weights (E54).
- **Table 1:** sources, period, resolution, how each is aligned to the decision hour (pitfall 14).

## 4. Methods

- **4.1 Model:** XGBoost, 110 inputs (106 live), settings and inputs chosen on 2024 (E55).
- **4.2 The forecast weather:** the five-run mean and range (E21, E36).
- **4.3 Baselines:** warnings + outlook as a fitted probability (E10); the best gust-only rule (E33, 57% of the
  model on 2024); a published setup replicated on our data (E9).
- **4.4 Evaluation design.** The section reviewers will read most closely:
  - 2020-2023 train, 2024 choose, 2025 score once;
  - the keep rule: 95% storm-day range above zero and 2 of 3 seeds;
  - storm-day bootstrap (12-12 UTC days, 1,000 resamples) and why hours aren't independent (pitfall 13);
  - PR-AUC and its ratio to the official forecasts; alert metrics at a fixed 0.75% share;
  - the look-ahead audit (E22) and the first version's leak (0.106 → 0.043; pitfall 11).
- **Figure 2:** timeline of what each year was used for, ending in the 2026 blind test.

## 5. Results

- **5.1 Headline (2025):** 0.102 (0.085-0.120), 4.72× warnings + outlook (4.20-5.31×), 1.18× the previous model.
  Alerts at 0.75%: 28.5% of new outages caught in time, about 1 alert in 6 followed by one.
  `ml/results/usa_final_2025.csv`. **Table 2.**
- **5.2 Without live outage data:** 4.51× (4.02-5.06×), 96% of the full model (E43, `live_usa_2025.csv`).
- **5.3 Where and when it works:** by state (map), by season and hour (E31), by outage type (E29), at strong gusts
  (where warnings win). **Figure 3:** ratio by state. **Figure 4:** precision-recall curves, model vs official.
- **5.4 Calibration:** reliability diagram; forecast-weather version runs high above 3%, corrected by a 2024 fit
  (E28). **Figure 5.**
- **5.5 Robustness:** other test years (E36), other outage sizes (E34), held-out counties (E38, E47),
  low-coverage counties (E48).

## 6. What else was tried: a fair comparison

- **Claim:** on this problem, gradient-boosted trees win alone; a graph network over neighbouring counties adds a
  small, repeatable gain only when averaged with them.
- **Evidence:**
  - graph networks vs hand-made neighbour inputs (E57b; `docs/networks.md`, figure 1);
  - attention + XGBoost: +3.5% on 2024, +1.7% on 2025;
  - tuning found nothing (E61, winner's curse shown on new seeds and 2024);
  - without outage data the average still gains 3.3% on 2025 (E63);
  - tabular foundation models: TabICL, Kumo, fine-tuned (E59, E60, E62), below XGBoost.
- **Table 3:** every model family on the same 2025 rows, same rule.
- **Disclose:** XGBoost got a full tuning study, the networks a smaller one; the foundation models were limited by
  an 8 GB GPU (contexts of 20-50k rows). Either close this with rented GPU hours or state it.

## 7. What the model learned

- Weather forecast vs place vs history (E39, E44, E45); roads and the trees along them (E49); county-wide canopy
  doesn't help consistently across states.
- **Figure 6:** input-group contributions.
- Keep short; it supports the result rather than being a separate claim.

## 8. Live forecast and blind test

- Frozen models, tags `live-v1.1` (MO + IL, since 1 Nov 2026) and `live-usa-v1` (lower 48, since 2 Dec 2026);
  forecasts committed hourly before the weather; input parity with training (parity checks).
- Preregistration (separate document, posted before EAGLE-I releases 2026).
- For the first submission: describe the test and its rules. Add the result in revision, or in a short follow-up
  paper if review moves faster than the release.

## 9. Discussion

- Uses: crew staging, mutual aid requests, public messaging; the alert budget as a utility's choice.
- Value: put the dollar estimate (\$365 million, \$222-527 million) in a supplement and label it illustrative.
- **Limitations:**
  - 2025 used once, with one input first tried on MO + IL 2025;
  - EAGLE-I coverage;
  - one weather point per county;
  - trained on actual weather, scored on forecasts;
  - archive timestamps vs real feed delays (E35);
  - the 2-hour lead (E37).

## 10. Conclusion

Three sentences: the result, the evaluation, the live test.

## Supplement

- The 16 pitfalls, condensed (a reviewer-friendly list of what can go wrong with this data).
- Full experiment log pointer (`docs/experiments.md`), every results file.
- Value estimate and its assumptions.
- Missouri + Illinois development history: where it started, 2.2× live model.

---

## Before submission

| Item | Status | Notes |
|---|---|---|
| Literature search to confirm the gap | Not started | Needed for the introduction's claim |
| A published method replicated on our data | Partly (E9) | Reviewers will ask for one more |
| Fair foundation-model comparison | Limited by hardware | Rent GPU hours or disclose |
| Robustness on the national model | Partly | E34 and E36 were run on earlier versions |
| Figures at journal quality | Not started | Site figures are a start |
| Code + data archive with DOI | Not started | Tag a release, Zenodo |
| Preregistration posted | Draft | `docs/paper/preregistration-2026.md` |
| Co-author: utility or meteorologist | Open | Adds credibility; may help with an arXiv endorsement |
| arXiv preprint | After the draft is solid | Fastest visible result |
