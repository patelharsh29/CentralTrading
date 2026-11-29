"""Finance-specific dictionary sentiment.

Method follows Loughran & McDonald (2011), "When Is a Liability Not a
Liability? Textual Analysis, Dictionaries, and 10-Ks" (Journal of Finance):
general-purpose sentiment dictionaries (e.g. Harvard GI) misclassify finance
text - "liability", "tax", "cost", "crude", "vice" are neutral in finance -
so word lists must be domain-specific, and tone is measured as

    tone = (positive - negative) / (positive + negative)

We add a +1 in the denominator so a single word doesn't produce +/-1, and
negation handling: a sentiment word preceded within three tokens by a
negator ("not", "no", "never", "without", ...) has its polarity flipped.

The word lists here are our own compact, headline-oriented lists. The full
LM Master Dictionary (free for academic use; commercial use requires a
licence from the authors) can be dropped in by pointing
``load_wordlists`` at it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

POSITIVE = frozenset("""
beat beats beating exceed exceeded exceeds exceeding surpass surpassed surpasses top tops topped
record records strong stronger strongest robust solid gain gains gained gaining rise rises rising rose
rally rallies rallied surge surges surged surging soar soars soared jump jumps jumped climb climbs climbed
upgrade upgraded upgrades outperform outperformed outperforms boost boosts boosted growth grow grows grew
improve improved improves improving improvement profit profits profitable profitability expand expands
expanded expansion accelerate accelerated accelerating raise raised raises upbeat optimistic optimism
bullish win wins won winning award awarded approval approved approves breakthrough innovative innovation
momentum recover recovered recovery rebound rebounded rebounds success successful successfully
favorable favourable positive higher highs peak demand partnership collaboration milestone
dividend buyback repurchase overweight buy accretive resilient efficient efficiency upside tailwind
tailwinds launch launches launched unveil unveils unveiled best leading leader
""".split())

NEGATIVE = frozenset("""
miss misses missed missing shortfall fall falls fell falling drop drops dropped dropping decline declines
declined declining plunge plunges plunged plunging slump slumps slumped tumble tumbles tumbled sink sinks
sank slide slides slid crash crashes crashed loss losses lose loses losing lost weak weaker weakest
weakness downgrade downgraded downgrades underperform underperformed underweight sell cut cuts cutting
lower lowered lowers slash slashes slashed warn warns warned warning warnings bearish pessimistic
lawsuit lawsuits sue sues sued litigation probe probes investigation investigations fraud scandal
penalty penalties fine fined fines violation violations recall recalls recalled breach breached
default defaults bankruptcy bankrupt insolvency layoff layoffs restructuring impairment writedown
writedowns delay delays delayed halt halted suspend suspended suspension resign resigns resigned
concern concerns worried worries worry fear fears risk risks threat threats volatile volatility
downturn recession slowdown slowing slower headwind headwinds pressure pressures decline deficit
debt dilution dilutive disappoint disappoints disappointed disappointing disappointment negative
adverse unfavorable unfavourable shortage shortages ban banned sanctions tariff tariffs
controls restrictions restricted creditwatch outflow outflows bubble overvalued expensive
""".split())

UNCERTAINTY = frozenset("""
may might could possibly uncertain uncertainty unclear unknown unpredictable speculative speculation
rumor rumors rumour reportedly considering consider weighing exploring potential potentially
approximately estimate estimates estimated volatile pending awaits await awaiting
""".split())

NEGATORS = frozenset("not no never without neither nor none cannot isn't wasn't aren't don't doesn't didn't won't".split())

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


@dataclass(frozen=True, slots=True)
class LexiconScore:
    sentiment: float  # -1..1
    positive: int
    negative: int
    uncertainty: float  # share of tokens that are uncertainty words


def score_text(text: str, positive: frozenset = POSITIVE, negative: frozenset = NEGATIVE) -> LexiconScore:
    tokens = _TOKEN.findall(text.lower())
    pos = neg = unc = 0
    for i, tok in enumerate(tokens):
        polarity = 1 if tok in positive else -1 if tok in negative else 0
        if tok in UNCERTAINTY:
            unc += 1
        if polarity == 0:
            continue
        if any(t in NEGATORS for t in tokens[max(0, i - 3) : i]):
            polarity = -polarity
        if polarity > 0:
            pos += 1
        else:
            neg += 1
    tone = (pos - neg) / (pos + neg + 1)
    return LexiconScore(tone, pos, neg, unc / max(len(tokens), 1))


def load_wordlists(path: str | Path) -> tuple[frozenset, frozenset]:
    """Load LM-format word lists: a CSV with 'Word', 'Positive', 'Negative' columns."""
    import csv

    pos, neg = set(), set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            word = row["Word"].lower()
            if row.get("Positive", "0") not in ("0", ""):
                pos.add(word)
            if row.get("Negative", "0") not in ("0", ""):
                neg.add(word)
    return frozenset(pos), frozenset(neg)
