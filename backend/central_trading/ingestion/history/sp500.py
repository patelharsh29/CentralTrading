"""Point-in-time S&P 500 membership since 1996.

Source: the open ``fja05680/sp500`` dataset on GitHub, compiled from the
index's historical change announcements. Each row is a date on which the
membership changed, with the full member list from that date on. It is
downloaded once and cached; ``membership()`` turns it into the dates x
symbols boolean frame that ``ml.stocks.prepare_dataset`` uses so that, on
every date, only that day's members are ranked.

Tickers are as they were at the time; a company that later changed ticker
appears under its old symbol until the change (so price coverage for old
symbols depends on the price source still knowing them).
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import httpx
import pandas as pd

from ...config import DATA_DIR

log = logging.getLogger(__name__)
URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
       "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
CACHE = DATA_DIR / "history" / "sp500_membership.csv"


def _raw(path: Path = CACHE, refresh: bool = False) -> pd.DataFrame:
    if refresh or not path.exists():
        r = httpx.get(URL, timeout=60, follow_redirects=True)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
    return pd.read_csv(path if path.exists() else io.StringIO(""), parse_dates=["date"])


def membership(path: Path = CACHE, refresh: bool = False) -> pd.DataFrame:
    """Change-dates x tickers, True where the ticker was a member from that date on."""
    raw = _raw(path, refresh)
    sets = [set(str(t).split(",")) for t in raw["tickers"]]
    tickers = sorted(set().union(*sets))
    frame = pd.DataFrame([[t in s for t in tickers] for s in sets], columns=tickers,
                         index=pd.DatetimeIndex(raw["date"]).tz_localize("UTC"))
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def ever_members(path: Path = CACHE) -> list[str]:
    return list(membership(path).columns)


__all__ = ["ever_members", "membership"]
