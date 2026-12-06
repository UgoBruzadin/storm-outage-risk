"""The frozen warnings + outlook baseline (ml/freeze_official.py): a chance for each decision row.

rows needs warn_svr, warn_tor, warn_wind, warn_winter (0/1) and spc_cat, as in the live jobs' inputs. A combination
not seen in 2020-2025 gets the overall rate, as models.RateBaseline does.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def chance(rows, region="usa"):
    meta = json.loads((HERE / f"{region}.json").read_text())
    by = meta["by"]
    table = pd.DataFrame(meta["table"])[by + ["rate"]]
    x = rows[by].astype("int64")
    return x.merge(table, on=by, how="left")["rate"].fillna(meta["overall_rate"]).to_numpy()
