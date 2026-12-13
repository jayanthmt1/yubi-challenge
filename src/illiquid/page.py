"""One self-contained HTML page of the valuations: no server, no internet, opens in any browser."""
import json
from pathlib import Path

import pandas as pd

from illiquid.engine import market_alert

FIELDS = ["bond_id", "status", "days_since_last_trade", "spread_bp", "price", "price_low_90", "price_high_90", "lending_value", "haircut_pct", "warning", "evidence", "comparable_bonds", "lending_held"]


def render(values: pd.DataFrame, c_under: float, c_over: float) -> str:
    rows = json.loads(values[FIELDS].to_json(orient="values", double_precision=4))  # NaN becomes null
    data = {"date": str(values.valuation_date.iloc[0]), "cUnder": c_under, "cOver": c_over, "rows": rows,
            "alert": market_alert(values.attrs.get("recent_misses")), "misses": values.attrs.get("recent_misses"),
            "feed": values.attrs.get("feed_alert", "")}
    # "<" is escaped so that text from the CSV can never close the script tag
    return Path(__file__).with_name("page.html").read_text().replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
