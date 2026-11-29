# News and sentiment pipeline

## What it does

Turns raw articles into numbers the engine and the models can use:

1. **Score** each (article, ticker) pair for sentiment (−1 to 1), relevance
   (0 to 1), event type, and magnitude (0 to 1).
2. **Aggregate** those scores into daily, time-decayed features aligned to
   trading days: `sent_score`, `sent_attention`, `sent_novelty`, and
   `news_count`.

Code: `backend/central_trading/sentiment/`. The LLM abstraction it uses is
in `backend/central_trading/llm/`.

## Scorers

| Name | How | Why |
|---|---|---|
| `lexicon` | Finance word lists, Loughran & McDonald (2011) tone formula, negation, uncertainty damping | Free, instant, deterministic. Every other scorer has to beat it. |
| `provider` | The feed's own per-ticker score (Alpha Vantage) | Free second opinion when the feed provides one |
| `hybrid` (default) | Average of provider and lexicon | More robust than either alone |
| `llm` | Claude reads each headline and summary and returns schema-validated JSON | Understands context ("good for a competitor, bad for us") and returns event type and magnitude |

Every scorer's name is versioned (`hybrid-v1`, `llm-v1:<model>`) and stored
with its scores. Changing a scorer therefore never silently mixes old and new
numbers, and two scorers can be compared on the same history.

Scores are cached per (article, ticker, scorer), so the LLM pays for each
article once. A backtest that runs again costs nothing. When no LLM is
configured, the `llm` scorer falls back to `hybrid` instead of failing.

## Why time decay, and why it depends on the event

A story's effect fades, but at different speeds:

- **Earnings** surprises drift for weeks (post-earnings-announcement drift:
  Ball & Brown 1968; Bernard & Thomas 1989). Half-life: 20 days.
- **Guidance, M&A, legal** stories are re-priced over days to weeks (10–15 days).
- **Analyst actions and chatter** are mostly absorbed within days
  (Womack 1996). Half-life: 2–3 days.

Weight is `relevance × magnitude × 0.5^(age / half_life(event))`. The
aggregate score divides by `sum(weights) + k`, which is a shrinkage prior
toward neutral: one minor story barely moves the score, while a cluster of
relevant recent news can push it toward ±1.

`sent_novelty` (today's new-story sentiment minus yesterday's level) is
there because prices react to surprises, not levels (Tetlock 2007).
`sent_attention` is decayed news volume: heavily covered names behave
differently (Barber & Odean 2008).

## Look-ahead bias

The single most important rule: **a story can only affect a day's signal if
it was published before that day's information cutoff.** Alpaca stamps daily
equity bars at midnight US/Eastern, so the close is `bar_ts + 16h` in both
EST and EDT. Crypto bars cover 24 hours. The engine trades at the *next*
bar's open, so this cutoff is strict and conservative. A test
(`test_features_have_no_look_ahead`) enforces it.

## Trade-offs and future improvements

- Relevance uses ticker-symbol matching. A ticker → company-name map
  (AAPL ↔ Apple) would raise recall for the lexicon scorer.
- FinBERT or another fine-tuned transformer can be added as one more
  registered scorer, at zero marginal cost per article, if GPU inference
  becomes available.
- The half-lives are priors. Step 4's purged cross-validation is the right
  place to tune them.
