"""Freeze the warnings + outlook baseline for the 2026 blind test (docs/paper/preregistration-2026.md).

The baseline every result is compared with: the share of decisions followed by a new outage, for each combination of
NWS warnings in force (severe thunderstorm, tornado, high wind, winter) and SPC Day 1 outlook category
(models.RateBaseline "official", as on 2025). Here it is fitted once on every decision of 2020-2025 (the full table,
not a sample: data.hourly_counts) and saved as a plain table, so the 2026 score uses a baseline fixed before 2026's
outages are known. Two tables: the lower 48 (for live-usa-v1 and network + XGBoost) and Missouri + Illinois (for
live-v1.1, fitted on those two states as its 2025 comparison was).

Usage: pixi run -e nn python -m ml.freeze_official        (needs the warehouse)
Writes live/model_official/{usa,mo_il}.json; apply with live/model_official/apply.py's chance().
"""
import json
from datetime import UTC, datetime
from pathlib import Path

from ml import data, models
from ml.forecast_test import LEAD
from ml.moving_window import THRESHOLD_PCT

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
OUT = Path(__file__).resolve().parents[1] / "live" / "model_official"
REGIONS = {"usa": None, "mo_il": ["29", "17"]}            # state FIPS: Missouri, Illinois


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    by = models.NEEDS_COLUMNS["official"]
    for name, states in REGIONS.items():
        counts = data.hourly_counts(THRESHOLD_PCT, YEARS, LEAD, by, states=states)
        m = models.build("official").fit(counts[by], counts.y, sample_weight=counts.weight)
        decisions = counts.groupby(by).weight.sum()
        table = [{**dict(zip(by, (int(v) for v in k), strict=True)), "rate": float(r), "decisions": int(decisions[k])}
                 for k, r in m.rates_.items()]
        meta = {"name": f"warnings + outlook ({name})", "fitted": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
                "years": YEARS, "threshold_pct": THRESHOLD_PCT, "lead_hours": LEAD, "by": list(by),
                "states": states or "lower 48", "overall_rate": m.overall_, "decisions": int(counts.weight.sum()),
                "outages": int((counts.weight * counts.y).sum()), "table": table,
                "unseen_combination": "overall_rate"}
        (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"{name}: {meta['decisions']:,} decisions, {meta['outages']:,} followed by a new outage, "
              f"{len(table)} combinations", flush=True)


if __name__ == "__main__":
    main()
