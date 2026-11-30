"""The lockbox: a final holdout you can only open on purpose, with a ledger.

Walk-forward testing keeps each *prediction* out of sample, but the
researcher sees every result and adapts. After enough iterations the whole
history has been "used". The lockbox is the last ``LOCKBOX_MONTHS`` of data,
removed from all research runs. When a tuned idea has cleared the
multiple-testing hurdle on the research window, you open the lockbox once to
see if it holds on data nobody has looked at.

The cut is purged: a row dated d has a label realised at d + horizon, so
rows whose label would land inside the lockbox lose their label in the
research dataset (Lopez de Prado 2018, AFML ch. 7). Otherwise the last
``horizon`` days of research would quietly train on lockbox returns.

Every opening is appended to ``<data>/research/lockbox_ledger.json``. A second
opening for the same market is allowed but flagged: the result is no longer
a clean holdout, and the ledger is the honest record of that.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ...config import DATA_DIR
from ..stocks import StockDataset

LOCKBOX_MONTHS = 12
LEDGER = DATA_DIR / "research" / "lockbox_ledger.json"


def lockbox_start(calendar: pd.DatetimeIndex, months: int = LOCKBOX_MONTHS) -> pd.Timestamp:
    return pd.Timestamp(calendar[-1]) - pd.DateOffset(months=months)


def cut(ds: StockDataset, months: int = LOCKBOX_MONTHS) -> tuple[StockDataset, pd.Timestamp]:
    """The research dataset: no rows inside the lockbox, no labels that reach into it."""
    start = lockbox_start(ds.calendar, months)
    start_pos = int(ds.calendar.searchsorted(start))
    row_pos = ds.row_positions()
    keep = row_pos < start_pos
    fwd = ds.fwd.copy()
    target = ds.target.copy()
    leaks = (row_pos + ds.horizon >= start_pos) & keep  # label realised inside the lockbox
    fwd.iloc[np.flatnonzero(leaks)] = np.nan
    target.iloc[np.flatnonzero(leaks)] = np.nan
    research = replace(ds, features=ds.features[keep], fwd=fwd[keep], target=target[keep],
                       calendar=ds.calendar[:start_pos], raw_tail={})
    return research, start


def ledger(path: Path = LEDGER) -> list[dict]:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def record_opening(market: str, hypothesis: str, result: dict, path: Path = LEDGER) -> dict:
    """Append an opening to the ledger; returns it with ``prior_openings`` filled in."""
    entries = ledger(path)
    prior = sum(1 for e in entries if e.get("market") == market)
    entry = {"at": datetime.now(timezone.utc).isoformat(), "market": market, "hypothesis": hypothesis,
             "prior_openings": prior, "clean": prior == 0, "result": result}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([*entries, entry], indent=1, default=str))
    return entry


__all__ = ["LEDGER", "LOCKBOX_MONTHS", "cut", "ledger", "lockbox_start", "record_opening"]
