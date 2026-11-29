"""News event taxonomy, a deterministic classifier, and per-event decay.

Why event types matter: different kinds of news move prices for different
lengths of time, so they should decay at different rates.

* Earnings surprises drift for weeks: post-earnings-announcement drift
  (Ball & Brown 1968; Bernard & Thomas 1989) runs roughly 60 trading days,
  so earnings news gets the longest half-life.
* M&A, guidance changes and litigation are re-priced over days to weeks.
* Analyst rating changes and generic chatter are mostly absorbed within
  a few days (Womack 1996).

The half-lives below encode those priors. They are config-like constants,
meant to be tuned by the signal models' purged cross-validation, not
treated as truth.
"""

from __future__ import annotations

import re
from enum import Enum


class EventType(str, Enum):
    EARNINGS = "earnings"
    GUIDANCE = "guidance"
    MERGER_ACQUISITION = "m_and_a"
    LEGAL_REGULATORY = "legal_regulatory"
    PRODUCT = "product"
    MANAGEMENT = "management"
    ANALYST = "analyst"
    CAPITAL_RETURN = "capital_return"
    MACRO = "macro"
    OTHER = "other"


# Half-life in calendar days for the exponential decay of a story's weight.
HALF_LIFE_DAYS: dict[EventType, float] = {
    EventType.EARNINGS: 20.0,
    EventType.GUIDANCE: 15.0,
    EventType.MERGER_ACQUISITION: 10.0,
    EventType.LEGAL_REGULATORY: 12.0,
    EventType.CAPITAL_RETURN: 10.0,
    EventType.MANAGEMENT: 7.0,
    EventType.PRODUCT: 5.0,
    EventType.ANALYST: 3.0,
    EventType.MACRO: 2.0,
    EventType.OTHER: 2.0,
}

# Prior "how much does this kind of news move a stock", 0..1. Used as the
# magnitude when a scorer can't estimate one itself (lexicon/provider).
BASE_MAGNITUDE: dict[EventType, float] = {
    EventType.EARNINGS: 0.9,
    EventType.GUIDANCE: 0.8,
    EventType.MERGER_ACQUISITION: 0.9,
    EventType.LEGAL_REGULATORY: 0.6,
    EventType.MANAGEMENT: 0.6,
    EventType.CAPITAL_RETURN: 0.5,
    EventType.PRODUCT: 0.4,
    EventType.ANALYST: 0.4,
    EventType.MACRO: 0.3,
    EventType.OTHER: 0.25,
}

# First match wins, so more specific categories come first.
_PATTERNS: list[tuple[EventType, re.Pattern[str]]] = [
    (EventType.GUIDANCE, re.compile(r"\b(guidance|outlook|forecast)s?\b", re.I)),
    (EventType.EARNINGS, re.compile(
        r"\b(earnings|eps|quarterly results|q[1-4] results|revenue|profit|beats? estimates|miss(es)? estimates)\b", re.I)),
    # Analyst actions before M&A: "upgrades X to buy" is not an acquisition.
    (EventType.ANALYST, re.compile(
        r"\b(upgrade\w*|downgrade\w*|price target|initiates? coverage|outperform|underperform|"
        r"overweight|underweight|creditwatch|rating)\b", re.I)),
    (EventType.MERGER_ACQUISITION, re.compile(
        r"\b(acquir\w*|acquisition|merger|merge|buyout|takeover|to buy|deal to purchase|tender offer)\b", re.I)),
    (EventType.LEGAL_REGULATORY, re.compile(
        r"\b(lawsuit|sues?|sued|litigation|settle\w*|probe|investigation|antitrust|sec |ftc|doj|fined?|"
        r"penalt\w*|recall|export controls?|sanction\w*|regulator\w*|fda)\b", re.I)),
    (EventType.MANAGEMENT, re.compile(
        r"\b(ceo|cfo|coo|chief executive|resign\w*|steps? down|appoint\w*|names? new|board of directors)\b", re.I)),
    (EventType.CAPITAL_RETURN, re.compile(
        r"\b(dividend|buyback|repurchase|share offering|stock split|secondary offering)\b", re.I)),
    (EventType.PRODUCT, re.compile(
        r"\b(launch\w*|unveil\w*|introduc\w*|release\w*|new product|partnership|collaborat\w*|contract)\b", re.I)),
    (EventType.MACRO, re.compile(r"\b(fed|federal reserve|inflation|interest rates?|tariff\w*|gdp|jobs report|cpi)\b", re.I)),
]


def classify_event(text: str) -> EventType:
    for event, pattern in _PATTERNS:
        if pattern.search(text):
            return event
    return EventType.OTHER


def coerce_event(value: str) -> EventType:
    try:
        return EventType(value)
    except ValueError:
        return EventType.OTHER
