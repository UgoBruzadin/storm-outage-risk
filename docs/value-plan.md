# What forecasts could be worth, lower 48: the redesigned estimate

Status (2026-12-01): built and run, with storm-day ranges, county customer mixes, one dollar year and the two-state
check. On the site (deck "What it's worth", write-up "What it could be worth").

## Why the old estimate had to go

The two-state dollar estimate (`ml/value_hourly.py`) doesn't scale to the country. Run on the lower 48 it gives
$130 M to $1.18 B in 2025 for the model without forecasts, and −$301 M to +$505 M for warnings + outlook
(`ml/results/value_hourly_2025.csv`, typical mix). The arithmetic isn't wrong. The two-state assumptions are applied
where they don't fit:

| Old assumption | Why it fails for 3,108 counties | Redesign |
|---|---|---|
| Staging costs $5,000 or $20,000 per county per 6 hours, whatever the county | Los Angeles County (3.76 M customers tracked, `data/app/regions.parquet`) and the median county (12,900) cost the same to cover | Cost scales with the job: crews needed × the state's crew-hour cost |
| The US customer mix everywhere | Almost all the value is businesses' outage costs, so the mix decides the answer | Each state's mix from EIA-861 2024 |
| One household income in the cost model | The ICE residential model takes income as an input; it was held at the survey's $69,243 | Each county's income relative to the US median (ACS 2024) |
| Unlimited crews | The old rule staged 5,000–88,000 spells nationwide, depending on the scenario | A crew pool per state, from its line workers (BLS) |
| A staged crew shortens outages by 10% or 25% | Nobody has measured it, here or in the cited literature | A grid of cuts, and each state's break-even cut |
| One national total | Hides where the value is, and where it's negative | States are the unit; the national row is their sum |

## The calculation

For each county *c* in state *s*, with every input known before 2025:

| Quantity | How it's computed | Source |
|---|---|---|
| Crew-hour cost, *rate_s* | 4 line workers × state mean wage ÷ 2,080 h × 2.0 loading, + $60 trucks and lodging × state price level ÷ 100 | BLS OEWS May 2025 (SOC 49-9051); BEA Regional Price Parities 2024 |
| Crews a staged outage needs, *crews_c* | the county's average customers out at a new outage's worst hour, 2020–2024, ÷ customers per crew (at least 1) | EAGLE-I; customers per crew is a scenario |
| Crew pool, *pool_s* | state line workers × share free to stage ÷ 4 | BLS OEWS; the share is a scenario |
| What an outage costs customers | ICE models with the state's customer mix and the county's relative income | Berkeley Lab ICE; EIA-861 2024; ACS 2024 |
| Avoidable loss | cost(length) − cost((1 − cut) × length) | cut is a grid |
| *L_c* | the county's average avoidable loss per new outage, 2020–2024 | |
| Revenue per customer-hour | the state's retail revenue ÷ customers ÷ 8,760 | EIA-861 2024 |

**The rule** (the same for every forecast): stage county *c* at hour *t* when *p* × *L_c* ≥ *crews_c* × *rate_s* × 6.
When more counties qualify in one hour than the state's pool can cover, the ones with the most expected value per crew
go first. A run of staged hours is one spell. It holds its crews from 2 hours after the first decision to 8 hours after
the last, and is charged *crews_c* × *rate_s* per hour. A crew is ready for a new outage if its county was staged at a
decision whose window holds the onset hour.

**Two ledgers, kept apart:**

| Ledger | Counts |
|---|---|
| Customers | the avoidable losses of the outages a crew was ready for |
| Utilities | pay the staging cost; get back the revenue of the customer-hours restored sooner |
| Net (society) | customers' avoided losses − staging cost. The revenue is a transfer from customers to utilities, so it isn't added |

For each state the output also includes net value per customer, the staging cost per customer per month (what it would
add to bills if a utility recovered it through rates), and the average residential bill.

**Scenarios:** customers per crew 1,000 or 3,000; pool 10% or 25% of line workers, or no limit (a check);
cut 2, 5, 10, 15, 20, 25, 35 and 50%. Forecasts: the model with five HRRR runs (raw and calibrated on 2024), the model
with weather so far, warnings + outlook, and perfect foresight. Outputs: `ml/results/value_states_2025.csv` (every
row) and `value_breakeven_2025.csv` (per state, forecast and scenario).

## Results (lower 48, 2025, 2025 dollars, pool 10% of line workers)

Net value (customers' avoided losses − standby cost), with the 95% range over resampled storm days
(`ml/results/value_ranges_2025.csv`):

| Forecast | 10%, 1 crew / 1,000 out | 10%, 1 / 3,000 | 25%, 1 / 1,000 | 25%, 1 / 3,000 |
|---|---|---|---|---|
| Perfect foresight | $1,517 M (1,170–2,000) | $1,745 M | $4,403 M | $4,841 M |
| Model + five HRRR runs, calibrated | **$365 M (222–527)** | $568 M (359–802) | $1,394 M (900–1,946) | $1,992 M (1,339–2,705) |
| Model + five HRRR runs, raw | $339 M (190–505) | $543 M | $1,354 M | $1,984 M |
| Model, weather so far | $197 M (98–308) | $386 M (216–568) | $979 M (602–1,416) | $1,657 M (1,055–2,300) |
| Warnings + outlook | $200 M (21–514) | $274 M (55–607) | $658 M (103–1,575) | $1,051 M (191–2,272) |

- **Model vs warnings + outlook, paired on the same resampled days:** +$166 M (−$152 to +$384 M), ahead in 87% of
  resamples at 10% / 1,000; +$294 M (−$28 to +$524 M), 96%, at 10% / 3,000; at 25%, ahead in 96%. Positive in
  every scenario, never with a range clear of zero. A year's value rests on a few large storms.
- **Break-even** (`value_breakeven_2025.csv`), staging planned for 10%: the calibrated model pays if crews actually
  shorten outages by 4.4–4.9%; planned for 25%, 10.1–11.2%. Warnings + outlook: 3.7–5.4% and 13.4–15.4%.
- **By state** (10%, 1,000, calibrated): staged in 46 of 49, negative in 7 (DE, FL, LA, MA, NM, UT, WY).
- **Calibration helps:** the calibrated model stages less than the raw one and nets more at every cut up to 25%
  (by $9–50 M); at 35–50% the raw one nets more.

### Check on two states (`ml/value_check_two_states.py`, `value_check_two_states_2025.csv`)

Missouri + Illinois, raw five-run model, from the published method's assumptions to the new ones, cumulatively
(flat $5,000 per county per 6 hours until step 5):

| Step | Cut 10% | Cut 25% |
|---|---|---|
| 0 old assumptions (lower-48 model) | $8.3 M | $32.8 M |
| 1 county income | $8.3 M | $32.8 M |
| 2 county customer mix | $4.9 M | $19.4 M |
| 3 state large-customer size | $5.2 M | $20.3 M |
| 4 2025 dollars | $8.6 M | $37.2 M |
| 5 crews × wages (1 / 1,000 out) | $4.1 M | $30.9 M |
| 6 crew pool 10% | $5.3 M (−1.6 to 14.4) | $27.4 M (3.6–58.8) |

Published (two-state model, `value_hourly.py`): $4.1 M and $24.4 M at $5,000. Step 0 is close to it; what remains
is the model and hourly vs 6-hour-block charging. The county mix lowers the value most (−41%), 2025 dollars raise it
most (+63% / +83%); income does nothing visible (households' costs are small). The new method lands where the old
one did.

## What changed to make it publishable (done 2026-12-01)

5. **Storm-day ranges:** per-day totals (outages on their onset's storm day, a spell's cost on its first decision's
   day), resampled 1,000 times as the scores are; paired with warnings + outlook on the same resamples.
6. **Two-state check:** above.
7. **County mix** from EIA-861 `Service_Territory` × each utility's own sector mix (a utility's customers spread
   evenly over the counties it serves; 3,036 of 3,053 regions matched, the rest use the state mix). **Large C&I
   size:** ln(state MWh per industrial customer) held inside the survey's minimum and 75th percentile (3.9–7.9;
   Sullivan et al. 2015 table 3-1).
8. **One dollar year:** ICE costs ×1.382 (CPI-U 2013 → 2025; the ICE report states 2013 dollars), EIA revenue
   2024 → 2025, wages already 2025. October 2025 CPI wasn't published (shutdown): 11-month average.

## Known simplifications

- The pool is checked at each decision hour, not over the whole time a spell holds its crews.
- Commercial customers are treated as ICE small C&I and industrial as medium/large C&I. ICE splits at 50 MWh a year,
  which EIA's sectors don't.
- Crews per outage uses customers out at the worst hour; real restoration depends on how many places the lines broke.

## Decisions for the user

1. **Per state or per utility** for the crew pool? Per utility is closer to reality but needs EIA-861 territories
   joined to every decision.
2. **Crew assumptions.** 4 per crew, 2.0 loading, $60 per crew-hour for trucks and lodging, 1,000 or 3,000 customers
   per crew. Is there a figure you trust (mutual-assistance rates, a PUC filing)?
3. **County maps,** or states only? County values rest on a few outages each.

## Not in scope

Utility-side savings beyond revenue (overtime avoided, regulatory penalties), outages under 5% of a county's
customers, and anything that needs utility data this project doesn't have.
