"""Article scorers: turn (article, ticker) into sentiment/relevance/event.

Five interchangeable scorers, selected by ``SENTIMENT_SCORER``:

* ``lexicon``  - Loughran-McDonald-style dictionary + rule-based events. Free,
                 instant, deterministic; the baseline every other scorer
                 must beat.
* ``provider`` - the feed's own per-ticker score when it has one (Alpha
                 Vantage), lexicon otherwise.
* ``hybrid``   - average of provider and lexicon when both exist. Default.
* ``llm``      - Claude (or whichever LLM is configured) reads the headline
                 and summary and returns sentiment, relevance, event type and
                 expected magnitude as schema-validated JSON. Best quality,
                 costs tokens; results are cached per article so history is
                 scored only once. Falls back to ``hybrid`` if no LLM is set up.
* ``finbert``  - FinBERT (Araci 2019; ProsusAI/finbert on Hugging Face), a BERT
                 model fine-tuned on financial news. Free, runs locally, batched
                 on the GPU when there is one (CUDA or Apple/AMD via MPS) in
                 half precision. Sentiment = P(positive) - P(negative); events
                 and relevance come from the lexicon rules. Falls back to
                 ``hybrid`` if ``transformers`` or the model is unavailable.

Every scorer has a versioned ``name`` that is stored with each score, so
changing a scorer never silently mixes old and new scores.
"""

from __future__ import annotations

import logging
import math
import re
from abc import ABC, abstractmethod

from ..config import Settings
from ..ingestion.types import AssetClass, NewsArticle, asset_class_for
from ..llm import LLMError, LLMMessage, LLMNotAvailableError, get_llm
from ..providers import ProviderRegistry
from .events import BASE_MAGNITUDE, EventType, classify_event, coerce_event
from .lexicon import score_text
from .types import ArticleScore

log = logging.getLogger(__name__)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def estimate_relevance(article: NewsArticle, ticker: str) -> float:
    """Heuristic: ticker in headline > in summary > only tagged; diluted by many tags."""
    names = {ticker.split("/")[0]} if asset_class_for(ticker) is AssetClass.CRYPTO else {ticker}
    pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b", re.I)
    base = 1.0 if pattern.search(article.title) else 0.7 if pattern.search(article.summary) else 0.4
    return base / math.sqrt(max(1, len(article.tickers)))


class SentimentScorer(ABC):
    name: str = "base"

    @abstractmethod
    def score(self, articles: list[NewsArticle], ticker: str) -> list[ArticleScore]: ...


scorer_registry: ProviderRegistry[SentimentScorer] = ProviderRegistry("sentiment scorer")


@scorer_registry.register("lexicon")
class LexiconScorer(SentimentScorer):
    name = "lexicon-v1"

    def __init__(self, settings: Settings | None = None) -> None:
        pass

    def score_one(self, a: NewsArticle, ticker: str) -> ArticleScore:
        lex = score_text(a.text)
        event = classify_event(a.text)
        # Uncertainty language damps conviction (LM 2011 uncertainty list).
        sentiment = lex.sentiment * (1.0 - min(0.5, 5 * lex.uncertainty))
        return ArticleScore(a.id, ticker, self.name, sentiment, estimate_relevance(a, ticker),
                            event, max(BASE_MAGNITUDE[event], abs(sentiment)))

    def score(self, articles, ticker):
        return [self.score_one(a, ticker) for a in articles]


@scorer_registry.register("provider")
class ProviderScorer(LexiconScorer):
    name = "provider-v1"

    def score_one(self, a, ticker):
        base = super().score_one(a, ticker)  # carries self.name already
        ps = a.provider_sentiment.get(ticker)
        if ps is None:
            return base
        # Alpha Vantage scores live roughly in [-0.35, 0.35] with >=0.35
        # labelled "Bullish"; rescale so their scale matches ours.
        return base._replace(sentiment=_clamp(ps.score / 0.35, -1, 1), relevance=_clamp(ps.relevance, 0, 1))


@scorer_registry.register("hybrid")
class HybridScorer(LexiconScorer):
    name = "hybrid-v1"

    def score_one(self, a, ticker):
        lex = super().score_one(a, ticker)
        ps = a.provider_sentiment.get(ticker)
        if ps is None:
            return lex
        provider_sent = _clamp(ps.score / 0.35, -1, 1)
        return lex._replace(
            sentiment=0.5 * (lex.sentiment + provider_sent),
            relevance=_clamp(0.5 * (lex.relevance + ps.relevance), 0, 1),
        )


_LLM_SYSTEM = """You are an equity and crypto news analyst. For each numbered article, judge its \
likely effect on the given ticker's price.

- sentiment: -1.0 (very bearish for this ticker) to 1.0 (very bullish). 0 if neutral or unclear.
- relevance: 0.0 (ticker only mentioned in passing) to 1.0 (the article is about this company/asset).
- event_type: the single best category.
- magnitude: 0.0 (routine noise) to 1.0 (major, likely price-moving news).

Judge from the perspective of the ticker's shareholders. News that is good for a competitor can be \
bad for this ticker. Return one entry per article, using the article's index."""

_LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "sentiment": {"type": "number"},
                    "relevance": {"type": "number"},
                    "event_type": {"type": "string", "enum": [e.value for e in EventType]},
                    "magnitude": {"type": "number"},
                },
                "required": ["index", "sentiment", "relevance", "event_type", "magnitude"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["scores"],
    "additionalProperties": False,
}


@scorer_registry.register("llm")
class LLMScorer(SentimentScorer):
    BATCH = 20  # articles per request: amortises the instructions across many items

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model_utility
        self.name = f"llm-v1:{self.model}"
        self._fallback = HybridScorer()

    def score(self, articles, ticker):
        out: list[ArticleScore] = []
        for i in range(0, len(articles), self.BATCH):
            batch = articles[i : i + self.BATCH]
            try:
                out += self._score_batch(batch, ticker)
            except LLMNotAvailableError:
                return out + self._fallback.score(articles[i:], ticker)
            except LLMError as exc:
                log.warning("LLM scoring failed (%s); using hybrid scorer for this batch", exc)
                out += self._fallback.score(batch, ticker)
        return out

    def _score_batch(self, batch: list[NewsArticle], ticker: str) -> list[ArticleScore]:
        listing = "\n\n".join(
            f"[{i}] {a.published_at:%Y-%m-%d} | {a.source}\nHeadline: {a.title}\nSummary: {a.summary[:600]}"
            for i, a in enumerate(batch)
        )
        result = get_llm().complete_json(
            [LLMMessage("user", f"Ticker: {ticker}\n\n{listing}")],
            schema=_LLM_SCHEMA, model=self.model, system=_LLM_SYSTEM,
            effort=self.settings.llm_effort_utility, max_tokens=8000,
        )
        by_index = {s["index"]: s for s in result.get("scores", [])}
        scores = []
        for i, a in enumerate(batch):
            s = by_index.get(i)
            if s is None:  # model skipped an item: score it deterministically
                scores.append(self._fallback.score_one(a, ticker))
                continue
            scores.append(ArticleScore(
                a.id, ticker, self.name,
                _clamp(s["sentiment"], -1, 1), _clamp(s["relevance"], 0, 1),
                coerce_event(s["event_type"]), _clamp(s["magnitude"], 0, 1),
            ))
        return scores


class _FinBert:
    """One FinBERT model per process, loaded lazily (it's ~440 MB) and shared by threads."""

    MODEL = "ProsusAI/finbert"
    _lock = None
    _loaded: tuple | None = None

    @classmethod
    def get(cls, device: str | None = None):
        import threading

        if cls._lock is None:
            cls._lock = threading.Lock()
        with cls._lock:
            if cls._loaded is None:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                from ..ml.zoo import torch_device

                dev = torch_device(device)
                tok = AutoTokenizer.from_pretrained(cls.MODEL)
                model = AutoModelForSequenceClassification.from_pretrained(cls.MODEL).eval().to(dev)
                if dev != "cpu":
                    model = model.half()  # inference only: fp16 halves memory traffic, ~2x faster on GPU
                labels = {v.lower(): k for k, v in model.config.id2label.items()}
                cls._loaded = (tok, model, dev, labels["positive"], labels["negative"], torch)
            return cls._loaded


def finbert_sentiment(texts: list[str], batch: int = 32, max_tokens: int = 128,
                      device: str | None = None) -> list[float]:
    """P(positive) - P(negative) per text, batched; dynamic padding keeps batches short."""
    tok, model, dev, pos, neg, torch = _FinBert.get(device)
    out: list[float] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i : i + batch], padding=True, truncation=True, max_length=max_tokens,
                      return_tensors="pt").to(dev)
            probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
            out.extend((probs[:, pos] - probs[:, neg]).tolist())
    return out


@scorer_registry.register("finbert")
class FinBertScorer(LexiconScorer):
    name = "finbert-v1"

    def __init__(self, settings: Settings | None = None) -> None:
        self._fallback = HybridScorer()

    def score(self, articles, ticker):
        if not articles:
            return []
        try:
            sents = finbert_sentiment([a.text[:1000] for a in articles])
        except Exception as exc:  # no transformers / no model download / device error
            log.warning("FinBERT unavailable (%s); using the hybrid scorer", exc)
            return self._fallback.score(articles, ticker)
        base = [LexiconScorer.score_one(self, a, ticker) for a in articles]
        return [b._replace(sentiment=_clamp(sv, -1, 1), magnitude=max(b.magnitude, abs(sv)))
                for b, sv in zip(base, sents, strict=True)]


def get_scorer(settings: Settings) -> SentimentScorer:
    return scorer_registry.create(settings.sentiment_scorer, settings)
