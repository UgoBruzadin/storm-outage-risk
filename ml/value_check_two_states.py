"""Missouri + Illinois: from the published two-state value estimate to the redesigned one, one change at a time.

The write-up's estimate (ml/value_hourly.py: $0.7-24.4 M for the model with five HRRR runs in 2025) and the new
state-by-state one (ml/value_states.py) differ in many ways. This runs the new code on Missouri + Illinois only,
starting from the old assumptions and switching to the new ones cumulatively, to show each step's effect:

  0  old assumptions        a flat staging price per county ($5,000 or $20,000 per 6 hours), no crew limit, the US
                            customer mix (88 / 11 / 1%), the ICE survey's household income and large-customer size,
                            2013 dollars; the lower-48 model's chances (raw five-run mean), not the two-state model's
  1  county income          ACS household income relative to the US median
  2  county mix             EIA-861 utilities serving each county
  3  large-customer size    the state's MWh per industrial customer, inside the survey's range
  4  2025 dollars           CPI-U
  5  crews x wages          crews needed (1,000 customers each) x the state's crew-hour cost, not a flat price
  6  crew pool              10% of the state's line workers

What stays different from the published table after step 0: the model (lower-48 vs two-state) and how a staging
spell is charged (by the hour here, by 6-hour block rounded up there).

Usage: pixi run python -m ml.value_check_two_states
Writes ml/results/value_check_two_states_2025.csv.
"""
import pandas as pd

from ml import data
from ml import value_states as v

STATES = ["17", "29"]                     # Illinois, Missouri
FORECAST = "Model + five HRRR runs"       # the raw five-run mean, as the published table
TYPICAL = {"mix_res": 0.88, "mix_com": 0.11, "mix_ind": 0.01}
FLAT = [5_000, 20_000]                    # the published staging prices per county per 6 hours
CUTS = [0.10, 0.25]
STEPS = ["0 old assumptions", "1 county income", "2 county mix", "3 large-customer size", "4 2025 dollars",
         "5 crews x wages", "6 crew pool 10%"]
OUT = data.ROOT / "data" / "cache" / "value_check"


def run(step, flat):
    """Total net value for MO + IL at each cut, with the changes up to `step` switched on."""
    k = STEPS.index(step)
    orig = {n: getattr(v, n) for n in ["predictions", "state_inputs", "region_income", "region_mix", "cpi_factor",
                                       "LARGE_MWH_LOG", "CUSTOMERS_PER_CREW", "POOL_SHARE", "CUTS", "FORECASTS",
                                       "RESULTS"]}
    try:
        def two_states():
            p = orig["predictions"]()
            return p[p.region_fips.str[:2].isin(STATES)]
        v.predictions = two_states
        v.FORECASTS = {FORECAST: v.FORECASTS[FORECAST], v.PAIRED_WITH: v.FORECASTS[v.PAIRED_WITH]}
        v.CUTS, v.RESULTS = CUTS, OUT
        if k < 1:
            v.region_income = lambda regions: pd.Series(1.0, index=regions)
        if k < 2:
            v.region_mix = lambda regions: pd.DataFrame(index=[], columns=list(TYPICAL), dtype=float)

        def states():
            s = orig["state_inputs"]()
            if k < 2:
                s = s.assign(**TYPICAL)
            if k < 5:                      # a flat price: one "crew" per county at flat / 6 per hour
                s = s.assign(rate=flat / 6)
            return s
        v.state_inputs = states
        if k < 3:
            v.LARGE_MWH_LOG = (6.6, 6.6)
        if k < 4:
            v.cpi_factor = lambda year: 1.0
        v.CUSTOMERS_PER_CREW = [1e12] if k < 5 else [1_000]
        v.POOL_SHARE = [None] if k < 6 else [0.10]
        v.main()
        r = pd.read_csv(OUT / "value_ranges_2025.csv")
        r = r[(r.state == "lower 48") & (r.forecast == FORECAST)]
        return {cut: g.iloc[0] for cut, g in r.groupby("cut")}
    finally:
        for n, val in orig.items():
            setattr(v, n, val)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for flat in FLAT:
        for step in STEPS:
            if STEPS.index(step) >= 5 and flat != FLAT[0]:
                continue                   # from step 5 on, the flat price no longer applies
            for cut, r in run(step, flat).items():
                rows.append({"step": step, "flat_price": flat if STEPS.index(step) < 5 else None, "cut": cut,
                             "net": r.net, "net_lo": r.net_lo, "net_hi": r.net_hi,
                             "customers_avoided": r.customers_avoided, "staging_cost": r.staging_cost})
                print(f"{step:24s} ${flat:>6,} cut {cut:.0%}: net ${r.net / 1e6:6.1f} M "
                      f"({r.net_lo / 1e6:.1f} to {r.net_hi / 1e6:.1f})", flush=True)
    pd.DataFrame(rows).to_csv(v.RESULTS / "value_check_two_states_2025.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
