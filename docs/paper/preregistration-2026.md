# Preregistration: blind test of frozen storm-outage forecasts on 2026

**Status: draft, not yet posted.** Register it on OSF (or AsPredicted) before DOE releases the EAGLE-I 2026 outage
records, and before anyone on the project looks at 2026 outage data from any source. Items marked **[review]** wait
for a literature review of how forecast-verification studies and preregistrations settle them; follow common practice
there rather than choosing here.

## 1. What is being tested

Three forecast models, frozen before 2026 outage records existed anywhere public, estimate each hour, for each county,
the chance of a **new outage**. A new outage means at least 5% of the county's customers out, after 24 hours with
none, starting in the 6 hours that begin 2 hours after the decision. They use only public data available at the
decision hour and no outage data.

| Model | Region | Frozen code | Trained on | Live since |
|---|---|---|---|---|
| **live-usa-v1** (primary) | Lower 48, 3,089 counties | storm-outage-risk tag `live-usa-v1`, commit `3a1bfd2` | 2020-2025 | 2 Dec 2026, 22 UTC |
| **live-v1.1** | Missouri + Illinois | tag `live-v1.1`, commit `a11b395` | 2020-2025 | 1 Nov 2026, 18 UTC |
| **network + XGBoost** (secondary) | Lower 48 | tag `live-usa-gnn-v1` (live/usa_gnn.py, live/model_usa_gnn/) | 2020-2025 | not deployed; replay only |

The network model averages a graph network over neighbouring counties with live-usa-v1's own XGBoost chance; its
XGBoost half is live-usa-v1, unchanged. The live forecasts are committed hourly to the public repository
storm-outage-live. Each commit's timestamp shows the
forecast existed before the weather it forecasts.

**What 2025 predicts.** These are the held-out results each model is expected to roughly repeat. Each model was
trained on 2020-2024 and scored on every 2025 decision.

| Model | PR-AUC 2025 (95% storm-day range) | × warnings + outlook |
|---|---|---|
| live-usa-v1 recipe | 0.0975 (0.0813-0.1139) | 4.51× (4.02-5.06×) |
| network + XGBoost recipe | 0.1008 (0.0853-0.1158) | 4.66× (4.18-5.22×) |
| live-v1.1 recipe (MO + IL) | **[fill from `live_2025.csv`]** | 2.2× |

Sources: `ml/results/live_usa_2025.csv`, `ml/results/live_usa_gnn_2025.csv` (its own resamples, so its ranges
differ slightly), and **[the MO + IL results file]**.

## 2. Hypotheses

- **H1 (primary).** live-usa-v1 ranks 2026's new outages better than NWS warnings + the SPC outlook: the ratio of
  PR-AUCs is above 1, and the lower end of its 95% storm-day range is above 1.
- **H2.** That ratio is at least **[review; draft: 3.0×]**. On 2025 it was 4.51×. This threshold says how much decline
  from 2025 would still count as "holds up".
- **H3.** live-v1.1 beats warnings + outlook on Missouri + Illinois (ratio above 1, lower end above 1).
- **H4 (secondary, replay only).** The network + XGBoost average beats live-usa-v1: the PR-AUC gain is
  above 0, the lower end of its range is above 0, and it was +3.3% on 2025.
- **H5 (descriptive, no threshold).** At the frozen alert level, report the share of alerted county-hours followed
  by a new outage, and the share of new outages with an alert in time. These are not tested.

## 3. The two test sets

The live record is short: about one month of 2026 for the lower 48, and two for Missouri + Illinois. December
brings few convective storms. A test on that alone would be weak. So two sets are scored, and the primary is set
now.

- **A. The live record.** Every decision hour in 2026 whose forecast was committed to storm-outage-live before its
  window started. This is the strictest test: no possible look-ahead. Hours the job missed are listed, not
  refilled.
- **B. The 2026 replay (primary for H1-H4).** The frozen code at its tag runs every decision hour of 2026, 1 Jan to
  31 Dec, on public archives (`live/replay.py`, `live/replay_v11.py`; started 6 Dec 2026):
  - HRRR runs as issued, from the AWS archive;
  - NWS warnings and SPC outlooks from the Iowa Environmental Mesonet;
  - the static files stored in the tag.

  No 2026 outage data exists in public until the EAGLE-I release. So the replay is as blind to outcomes as the live
  run. It differs only in that the archives, not the live feeds, supply the inputs. Run the replay and commit its
  forecasts, with a checksum, **before** the release. Then they are fixed before any outcome exists.

B is primary and A confirmatory **[review: confirm against common practice]**. If B can't be finished before the
release, A becomes primary, with its small size stated.

**Two differences between the replay and the live jobs, both found while building the replay:**
- *Missouri + Illinois past weather.* live-v1.1 reads the past 12 hours from Open-Meteo's live API, which serves
  only hours counted back from now. The replay reads the same HRRR fields from the AWS archive instead (run h-1,
  forecast hour 1) and changes nothing else in the tag's code. The archive reproduces the warehouse values the model
  was trained on (to 10⁻⁶, `ml/results/live_usa_parity.csv`). Open-Meteo no longer does: on 6 Dec 2026, its values
  for the same coordinates and 2025 hours differ from those it served when the warehouse was built (gusts almost
  never equal, temperatures up to 1.2 °C apart). So **the live MO + IL record (set A) ran on inputs that drifted
  from training**: on 20 Nov 2026 the live and replayed chances differ by up to 5.6×10⁻⁴ (on chances near 0.01). The replay is the version
  that matches training. Both are scored; set A for MO + IL is reported with this caveat.
- *Lower 48.* live-usa-v1 reads only the archive, so its replay runs the tag's code unchanged. The replay fetches
  each HRRR run once for the five decisions that use it, caches host-name lookups, and restarts after a hang; none
  of these changes a value.

## 4. Outcome data and label

- **Source:** DOE/ORNL EAGLE-I county outage snapshots for 2026, as first released. A later revision is reported
  separately.
- **Label:** exactly the training code's (storm-outage-risk at the model's tag): the 5% threshold of the county's
  customers, 24 hours without one before, the onset in the window. EAGLE-I's county customer counts for 2026 are
  used as released.
- **Data cleaning:** the same dbt models as training (missing rows are not zero outages, duplicate snapshots,
  county code fixes; writeup pitfalls 1-5). Any change the 2026 data forces is logged as a deviation (§ 8).

## 5. The baseline: warnings + outlook

- A model of the same kind as on 2025: the share of decisions followed by a new outage, for each combination of
  NWS warnings in force (severe thunderstorm, tornado, high wind, winter) and SPC Day 1 outlook category. **Frozen
  now:** fitted once on every decision of 2020-2025 and saved as plain tables, `live/model_official/usa.json`
  (152,784,708 decisions, 849,359 followed by a new outage, 60 combinations) and `mo_il.json` (Missouri + Illinois,
  10,855,295 decisions, 42 combinations), in tag `live-usa-gnn-v1` (`ml/freeze_official.py`). A combination not
  seen in 2020-2025 gets the overall rate. It is scored on the replay's own saved inputs.
- Ties: the baseline gives equal scores to many county-hours. PR-AUC handles ties as scikit-learn's
  `average_precision_score` does. For alert metrics, tied hours at the cut-off are chosen at random with seed 0
  (writeup, note under the alert table).

## 6. Analysis

- **Decisions scored:** every county-hour in the test set with a forecast and a label. Counties with no EAGLE-I rows
  in 2026 are dropped and counted. The 17 counties flagged unreliable (`outlook_shapes.json`) get scored in PR-AUC
  but not in alert metrics, as on 2025 **[review]**.
- **Primary metric:** PR-AUC (average precision, unweighted, every decision) and its ratio to warnings + outlook on
  the same decisions.
- **Uncertainty:** bootstrap over storm days. A storm day runs 12 UTC to 12 UTC, with 1,000 resamples and seed 0.
  The range runs from the 2.5th to the 97.5th percentile of each ratio or gain (code: `ml/uncertainty.py` at the
  tag).
- **Alert metrics (H5):** at each model's frozen alert level (live-usa-v1: 0.1008; live-v1.1: 0.0738;
  network + XGBoost: 0.0962). Precision, the share of outage hours alerted, and the share of new outages with an
  alert in time. Also report them at the top 0.75% of 2026 county-hours, for comparison with 2025.
- **Reported in full whatever the outcome:**
  - per state, by season, by outage size (5%, 10%, 25%);
  - calibration (predicted vs observed by decile);
  - the five-run range's coverage.

  These are descriptive and have no thresholds.
- **No multiple-comparison correction** for H1-H3: they are separate models and regions, each with its own claim.
  H4 is secondary.

## 7. What would count as failure

- H1 fails if the lower end of the ratio's range is at or below 1. That is reported as the main result.
- H2 fails if the ratio is below the threshold. The paper then reports how far it fell from 2025 and the likely
  causes (coverage changes in EAGLE-I, a quiet year, feed differences), labelled as explanations after the fact.
- No model, setting, threshold or alert level changes after this is posted. A model trained later can be scored on
  2026 but must be labelled as not blind.

## 8. Deviations

Every departure from this plan is listed with its date and reason in `docs/experiments.md` under the blind-test
entry. This covers a data problem, a job failure, or a code bug that stops the frozen code from running. A bug fix
that changes forecasts makes the affected hours non-blind. They are reported both ways.

## 9. Timeline

| When | What |
|---|---|
| Done, 6 Dec 2026 | Baseline frozen; network model tagged; replay of 1 Jan-5 Dec started |
| Before posting | Literature review; settle the **[review]** items |
| After 31 Dec 2026 | Replay the rest of December |
| December 2026 | Post this preregistration; it gets a timestamp and DOI |
| Before the EAGLE-I 2026 release | Run the 2026 replay (set B), commit its forecasts and checksums |
| EAGLE-I 2026 release (about late 2027) | Build the 2026 labels, score sets A and B once, publish the results whatever they show |

## 10. Who did what, and what was seen

- The models were chosen on 2024. 2025 was scored once per model, except for one input first tried on Missouri +
  Illinois 2025, and the network, whose 2025 score was a second look.
- As of posting, no project member has looked at 2026 outage data from EAGLE-I or other trackers (such as
  PowerOutage.us). News of large 2026 storms is unavoidable; it played no part in any model choice, since every
  model was frozen before or without looking at 2026 outcomes. **[confirm before posting]**
