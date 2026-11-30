"""AI auto-traders: rank the whole market, size with HAR vol, trade (paper by default).

Two services:

``ModelService`` (shared by every user of an asset class)
    Builds the model the auto-traders follow, at most about once a day,
    because training on hundreds of symbols takes minutes:

    1. Universe: the ``stock_model_universe`` (500) most liquid US stocks,
       or the ``crypto_model_universe`` (30) most liquid USD crypto pairs,
       by dollar volume (``UniverseService.liquid_symbols``). Broad index
       ETFs are removed from the *stock* ranking: they are the benchmark,
       not candidates, and ranking SPY against its own constituents mixes
       a diversified fund into a stock-selection model.
    2. History: ``model_history_years`` (6) of adjusted daily bars, bulk
       fetched and cached (``UniverseService.daily_panel``).
    3. Models: ``ml.stocks.rank_stocks`` (Gu, Kelly & Xiu 2020 style
       cross-sectional ranker, SPY as the market) or
       ``ml.crypto.walk_forward_crypto`` + ``latest_crypto`` (Liu, Tsyvinski
       & Wu 2022 factors with a Bitcoin trend regime). Both evaluate the ML
       ensemble *and* the documented factor rule out of sample and pick the
       ML ranking only if it passes ``ml.evaluation.has_skill``.
    4. Backtest: ``autotrader.backtest.simulate_autotrader`` on the same
       out-of-sample scores, with default settings, after costs, against
       SPY/BTC and the equal-weight universe.
    5. Store both as ``ModelRun`` rows (``kind="picks"`` and
       ``kind="backtest"``), the shared contract read by the markets page,
       strategy chat and the auto-trader.

``AutoTraderService`` (one user's traders)
    ``start`` -> ``rebalance`` -> (``pause``/``resume``) -> ``stop``.
    A rebalance turns the latest picks into target weights with
    ``autotrader.portfolio.build_portfolio`` (inverse HAR-vol weights scaled
    to the risk level's vol target; see that module), diffs them against
    the trader's *own* holdings, and sends the difference through
    ``risk.check_orders`` and ``brokers.broker_for_user``, recording every
    order as an ``OrderRecord`` with ``strategy_id = trader.id``.

Design rules worth knowing:

* **The trader only touches what it owns.** ``AutoTrader.holdings`` is the
  trader's ``{symbol: qty}``; shares the user bought by hand (or another
  strategy owns) are never sold. Before each rebalance the claim is capped
  at what the broker actually holds, so shares the user sold, or that the
  portfolio's Cash out liquidated, are not "sold again".
* **A fixed dollar budget.** ``settings.allocation`` is what the trader may
  have invested. Weights are fractions of it. If the account has less cash
  than the plan needs, the budget shrinks to what is fundable (no margin).
* **Small drifts are not traded.** A held name is only resized when its
  change exceeds ``REBALANCE_BAND`` of the budget: trading every tiny
  deviation costs spread on each rebalance for no measurable risk benefit
  (the "no-trade region" of optimal rebalancing under costs; Leland 2000,
  Garleanu & Pedersen 2013). New positions and exits always trade.
* **Data before writes.** Market data (which caches bars through its own
  DB session) is fetched before this session writes anything, so SQLite
  never sees two writers from one request.
* **P&L from the audit trail.** The trader's cash flows are the sum of its
  own non-failed ``OrderRecord``s, so P&L = holdings value + net cash flow,
  independent of later allocation edits.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.tiers import get_tier
from ..brokers import BrokerError, BrokerProvider, OrderRequest, broker_for_user
from ..config import Settings, get_settings
from ..db import session_scope
from ..ingestion.types import normalize_symbol
from ..risk import RiskLimits, check_orders
from ..risk.vol_sizing import HISTORY_DAYS, ewma_vol_series, har_vol_series
from ..trading.models import EquitySnapshot, OrderRecord
from .backtest import PERIODS_PER_YEAR, simulate_autotrader
from .models import AutoTrader, ModelRun
from .portfolio import MIN_PERCENTILE, PortfolioPlan, build_portfolio
from .schemas import VOL_TARGET, AutoTraderSettings

log = logging.getLogger(__name__)

ASSET_CLASSES = ("stocks", "crypto")
#: The market each model is measured against and (stocks) conditioned on.
BENCHMARK = {"stocks": "SPY", "crypto": "BTC/USD"}
#: Broad index / sector ETFs kept out of the stock *ranking* (see module docstring).
INDEX_ETFS = frozenset({
    "SPY", "VOO", "IVV", "VTI", "QQQ", "QQQM", "IWM", "DIA", "RSP", "VEA", "VWO", "EFA", "EEM", "AGG", "BND",
    "TLT", "IEF", "SHY", "HYG", "LQD", "GLD", "SLV", "USO", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP",
    "XLU", "XLB", "XLRE", "XLC", "SMH", "SOXX", "ARKK", "TQQQ", "SQQQ", "SPXL", "SPXS", "UVXY", "VXX", "VIXY",
})
#: Picks older than this trigger a refresh (the spec's "refresh if older than 1 day").
MODEL_MAX_AGE = timedelta(days=1)
#: Default zoo for the walk-forward. ``None`` = every installed model (the
#: full Gu-Kelly-Xiu style ensemble); pass a shorter list to trade breadth
#: for speed (Builder B measured ~4.5 min for all 7 on 500 stocks x 6 years).
DEFAULT_MODELS: Sequence[str] | None = None
#: Settings the stored backtest is run with (the defaults a new user sees).
BACKTEST_CAPITAL = 100_000.0
#: Resize a held name only when the trade exceeds this share of the budget.
REBALANCE_BAND = 0.01
#: Orders smaller than this (dollars) are skipped; risk.check_orders rejects them anyway.
MIN_ORDER = 1.0
#: Extra candidates beyond max_positions that get a vol forecast (exclusions, gaps).
CANDIDATE_BUFFER = 10
#: Live sizing needs HAR's two years of training data plus slack for holidays.
LIVE_HISTORY = timedelta(days=HISTORY_DAYS + 90)
QTY_DIGITS = {"stocks": 4, "crypto": 6}
FAILED = ("rejected", "error")


class AutoTraderError(Exception):
    """A user-facing failure with an HTTP-ish status (400 bad request, 403, 404, 409 conflict)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _check_class(asset_class: str) -> str:
    if asset_class not in ASSET_CLASSES:
        raise AutoTraderError(f"asset class must be one of {', '.join(ASSET_CLASSES)}", 400)
    return asset_class


def _aware(dt: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; every timestamp in the system is UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _clean(obj):
    """JSON-safe copy: numpy scalars -> Python, NaN/inf -> None, timestamps -> ISO strings."""
    if isinstance(obj, Mapping):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    return obj


def floor_qty(qty: float, asset_class: str) -> float:
    """Round a quantity *down* to the broker's precision (never buy more than the plan)."""
    scale = 10 ** QTY_DIGITS[asset_class]
    return math.floor(max(qty, 0.0) * scale + 1e-9) / scale


def vol_fn_for(asset_class: str, model: str = "har"):
    """The causal annualised vol series used for sizing, per asset class.

    Crypto uses a rolling two-year HAR fit (``train_window=504``): Builder D's
    validation found an expanding fit over-forecasts crypto vol (bias 1.1-1.3)
    because crypto volatility fell after 2021, which would under-invest.
    """
    ppy = PERIODS_PER_YEAR[asset_class]
    window = 504 if asset_class == "crypto" else None

    def fn(df: pd.DataFrame) -> pd.Series:
        if model == "ewma":
            return ewma_vol_series(df, periods_per_year=ppy)
        return har_vol_series(df, periods_per_year=ppy, train_window=window)

    return fn


def _universe(settings: Settings, universe=None):
    if universe is not None:
        return universe
    from ..universe.service import UniverseService  # local: universe imports autotrader.models lazily

    return UniverseService(settings)


# =============================================================================
# Model runs
# =============================================================================
_REFRESH_LOCK = threading.Lock()
_REFRESHING: dict[str, threading.Thread] = {}
_LAST_ERROR: dict[str, str] = {}
# One build at a time per market *within a process*: the worker's model thread
# and its trading thread may both find a run stale; the second waits (or, when
# it can't afford to, uses the previous run) instead of training twice.
_BUILD_LOCKS: dict[str, threading.Lock] = {"stocks": threading.Lock(), "crypto": threading.Lock()}
# Across processes (API vs worker) the state lives in the database, as a
# ``ModelRun(kind="build_state")`` row per market. A "running" state older than
# this is treated as abandoned (the builder crashed or was killed).
BUILD_STALE_AFTER = timedelta(hours=3)


def _set_build_state(asset_class: str, state: str, error: str | None = None) -> None:
    """Record the build state where every process can see it (one row per market)."""
    try:
        with session_scope() as db:
            db.execute(delete(ModelRun).where(ModelRun.asset_class == asset_class, ModelRun.kind == "build_state"))
            db.add(ModelRun(asset_class=asset_class, kind="build_state",
                            result={"state": state, "error": error, "at": datetime.now(timezone.utc).isoformat()}))
    except Exception:  # status is advisory; never fail a build over it
        log.warning("could not record %s build state %s", asset_class, state, exc_info=True)


def _build_state(asset_class: str) -> dict | None:
    try:
        with session_scope() as db:
            row = db.scalars(select(ModelRun).where(ModelRun.asset_class == asset_class,
                                                    ModelRun.kind == "build_state")).first()
            return dict(row.result or {}) if row else None
    except Exception:
        return None


def _parse_ts(value) -> datetime:
    try:
        ts = datetime.fromisoformat(str(value))
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=timezone.utc)


def choose_mode(ml_skill: bool, factor_skill: bool, have_benchmark: bool = True) -> str:
    """Which method the auto-trader follows. Fixed in advance, never tuned on results.

    1. The ML ensemble, if its out-of-sample record passes ``has_skill``.
    2. Otherwise the factor rules, if *their* record passes.
    3. Otherwise the benchmark itself (SPY / BTC): trading a ranking that has
       not beaten the market is worse for the user than holding the market.
       Picking whichever method merely *looked* best would be selection on
       noise; requiring a significant record first is the honest default.
    """
    if ml_skill:
        return "ml_ensemble"
    if factor_skill:
        return "factor_rules"
    return "index" if have_benchmark else "factor_rules"


class ModelService:
    """Build, store and serve the daily model run per asset class (see module docstring)."""

    def __init__(self, settings: Settings | None = None, *, universe=None,
                 models: Sequence[str] | None = DEFAULT_MODELS, allow_index: bool = True) -> None:
        self.settings = settings or get_settings()
        self._universe = universe
        self.models = list(models) if models is not None else None
        # False forces a ranking even without skill (tests of multi-name books).
        self.allow_index = allow_index

    @property
    def universe(self):
        self._universe = _universe(self.settings, self._universe)
        return self._universe

    # -- building ----------------------------------------------------------
    def universe_symbols(self, asset_class: str) -> list[str]:
        """The ranked universe: most liquid names, index ETFs removed for stocks."""
        n = self.settings.stock_model_universe if asset_class == "stocks" else self.settings.crypto_model_universe
        if asset_class == "stocks":
            ranked = self.universe.liquid_symbols("stocks", n + len(INDEX_ETFS))
            return [s for s in ranked if s not in INDEX_ETFS][:n]
        return self.universe.liquid_symbols("crypto", n)

    def build(self, asset_class: str, now: datetime | None = None) -> tuple[dict, dict]:
        """Run the models and the backtest. Returns ``(picks_result, backtest_result)``; no DB rows written."""
        from ..ml.crypto import latest_crypto, market_close, regime_series, walk_forward_crypto
        from ..ml.stocks import rank_stocks

        _check_class(asset_class)
        now = now or datetime.now(timezone.utc)
        symbols = self.universe_symbols(asset_class)
        if not symbols:
            raise RuntimeError(f"no liquid {asset_class} symbols available")
        bench_sym = BENCHMARK[asset_class]
        start = now - timedelta(days=round(365.25 * self.settings.model_history_years))
        fetch = list(dict.fromkeys([*symbols, bench_sym]))
        panel = self.universe.daily_panel(fetch, start, now)
        bench_df = panel.get(bench_sym)
        try:
            names = {a["symbol"]: a.get("name") or a["symbol"] for a in self.universe.assets(asset_class)}
        except Exception as exc:  # names are cosmetic; never fail a model run over them
            log.warning("asset names unavailable for %s: %s", asset_class, exc)
            names = {}
        log.info("model run %s: %d symbols, %d with history", asset_class, len(symbols), len(panel))

        exposure = None
        if asset_class == "stocks":
            ranked = {s: df for s, df in panel.items() if s in symbols}
            market = bench_df["close"] if bench_df is not None and not bench_df.empty else None
            picks, evaluation = rank_stocks(ranked, market, models=self.models, names=names)
            predictions = evaluation.get("predictions")
            backtest_panel = ranked
        else:
            ranked = {s: df for s, df in panel.items() if s in symbols}
            btc = bench_df["close"] if bench_df is not None and bench_sym not in symbols else None
            wf = walk_forward_crypto(ranked, models=self.models, btc=btc)
            picks = latest_crypto(ranked, self.models, wf=wf, btc=btc, names=names)
            predictions = wf.get("predictions")
            backtest_panel = ranked
            try:
                exposure = regime_series(market_close(ranked, btc)[0].dropna())["exposure"]
            except ValueError:
                exposure = None

        evaluation_skill = (evaluation if asset_class == "stocks" else wf)
        mode = choose_mode(bool(evaluation_skill.get("skill")),
                           bool((evaluation_skill.get("factor") or {}).get("skill")),
                           self.allow_index and bench_df is not None and not bench_df.empty)
        picks = dict(picks)
        picks["ml_skill"] = bool(evaluation_skill.get("skill"))
        picks["factor_skill"] = bool((evaluation_skill.get("factor") or {}).get("skill"))
        if mode == "index":
            picks["model_used"] = "index"
            picks["index_symbol"] = bench_sym
            picks["index_name"] = names.get(bench_sym) or bench_sym
            picks["index_reason"] = ("Neither the machine-learning ranking nor the factor rules beat the "
                                     f"average {'stock' if asset_class == 'stocks' else 'coin'} out of sample, "
                                     f"so the auto-trader holds {bench_sym} until one of them does. "
                                     "The rankings below are shown for information only.")
        elif mode == "factor_rules" and picks.get("model_used") == "ml_ensemble":
            picks["model_used"] = "factor_rules"
        used = picks.get("model_used") or "factor_rules"
        col = {"ml_ensemble": "score", "factor_rules": "factor", "index": "index"}
        if used == "index" and predictions is not None and len(predictions):
            # The index backtest holds the benchmark on the same rebalance dates.
            dates = pd.Index(predictions["date"]).unique()
            predictions = pd.concat([predictions, pd.DataFrame({"date": dates, "symbol": bench_sym, "index": 1.0})],
                                    ignore_index=True)
            backtest_panel = {**backtest_panel, bench_sym: bench_df}
        bench_close = bench_df["close"] if bench_df is not None and not bench_df.empty else None
        bt_settings = AutoTraderSettings(allocation=BACKTEST_CAPITAL)
        vol_fn = vol_fn_for(asset_class, self.settings.vol_model)

        def run(method: str) -> dict:
            preds = predictions
            if method == "index" and preds is not None:
                preds = preds[preds["symbol"] == bench_sym]
            return simulate_autotrader(preds, backtest_panel, asset_class, score_col=col[method],
                                       settings=bt_settings, benchmark=bench_close, benchmark_name=bench_sym,
                                       exposure=exposure, vol_fn=vol_fn, capital=BACKTEST_CAPITAL,
                                       model_used=method)

        backtest = run(used)
        # The other methods' scores exist even when they lack skill; showing what
        # trading them *would* have done is the honest answer to "why not use ML?".
        comparison = {used: backtest.get("metrics", {})}
        for other in ("ml_ensemble", "factor_rules"):
            if other != used and predictions is not None and len(predictions) and col[other] in predictions:
                comparison[other] = run(other).get("metrics", {})
        backtest["comparison"] = comparison
        backtest["universe_size"] = len(backtest_panel)
        backtest["as_of"] = picks.get("as_of") or now.isoformat()
        picks["generated_at"] = now.isoformat()
        picks["benchmark"] = bench_sym
        picks["vol_model"] = self.settings.vol_model
        picks["backtest_summary"] = {"metrics": backtest.get("metrics", {}),
                                     "benchmark_metrics": backtest.get("benchmark_metrics", {}),
                                     "universe_metrics": backtest.get("universe_metrics", {})}
        return _clean(picks), _clean(backtest)

    def refresh(self, asset_class: str, now: datetime | None = None) -> ModelRun:
        """Build and store a new picks + backtest run (blocking: minutes on a full universe)."""
        _set_build_state(asset_class, "running")
        try:
            picks, backtest = self.build(asset_class, now)
        except Exception as exc:
            _set_build_state(asset_class, "error", str(exc) or type(exc).__name__)
            raise
        with session_scope() as db:
            run = ModelRun(asset_class=asset_class, kind="picks", result=picks)
            db.add(run)
            db.add(ModelRun(asset_class=asset_class, kind="backtest", result=backtest))
            db.flush()
        _set_build_state(asset_class, "done")
        _LAST_ERROR.pop(asset_class, None)
        log.info("stored %s model run %s (%s, %d picks)", asset_class, run.id, picks.get("model_used"),
                 len(picks.get("picks") or []))
        return run

    # -- background refresh ---------------------------------------------------
    @staticmethod
    def is_running(asset_class: str) -> bool:
        """True while a build runs here *or* in another process (e.g. the worker)."""
        with _REFRESH_LOCK:
            t = _REFRESHING.get(asset_class)
            if t is not None and t.is_alive():
                return True
        if _BUILD_LOCKS[asset_class].locked():
            return True
        state = _build_state(asset_class)
        return bool(state and state.get("state") == "running"
                    and datetime.now(timezone.utc) - _parse_ts(state.get("at")) < BUILD_STALE_AFTER)

    @staticmethod
    def last_error(asset_class: str) -> str | None:
        if asset_class in _LAST_ERROR:
            return _LAST_ERROR[asset_class]
        state = _build_state(asset_class)
        return state.get("error") if state and state.get("state") == "error" else None

    def refresh_in_background(self, asset_class: str) -> bool:
        """Start a refresh thread unless one is running. Returns True if one is now running."""
        _check_class(asset_class)
        with _REFRESH_LOCK:
            t = _REFRESHING.get(asset_class)
            if t is not None and t.is_alive():
                return True

            def work() -> None:
                try:
                    with _BUILD_LOCKS[asset_class]:  # never two builds of one market in a process
                        self.refresh(asset_class)
                except Exception as exc:  # logged + surfaced via last_error; never crash the API
                    log.exception("model refresh failed for %s", asset_class)
                    _LAST_ERROR[asset_class] = str(exc) or type(exc).__name__

            t = threading.Thread(target=work, name=f"model-refresh-{asset_class}", daemon=True)
            _REFRESHING[asset_class] = t
            t.start()
        return True

    @staticmethod
    def wait(asset_class: str, timeout: float | None = None) -> None:
        """Block until a running background refresh finishes (tests, CLI)."""
        with _REFRESH_LOCK:
            t = _REFRESHING.get(asset_class)
        if t is not None:
            t.join(timeout)

    # -- reading -----------------------------------------------------------
    @staticmethod
    def latest_run(asset_class: str, kind: str = "picks", db: Session | None = None) -> ModelRun | None:
        stmt = (select(ModelRun).where(ModelRun.asset_class == asset_class, ModelRun.kind == kind)
                .order_by(ModelRun.created_at.desc()).limit(1))
        if db is not None:
            return db.scalars(stmt).first()
        with session_scope() as s:
            return s.scalars(stmt).first()

    @staticmethod
    def is_stale(run: ModelRun | None, now: datetime | None = None) -> bool:
        if run is None:
            return True
        now = now or datetime.now(timezone.utc)
        return now - _aware(run.created_at) > MODEL_MAX_AGE

    def latest(self, asset_class: str, *, db: Session | None = None, refresh_if_stale: bool = True,
               now: datetime | None = None) -> ModelRun | None:
        """Newest picks run (possibly stale); starts a background refresh when it is missing or old."""
        _check_class(asset_class)
        run = self.latest_run(asset_class, "picks", db)
        if refresh_if_stale and self.settings.model_refresh_in_api and self.is_stale(run, now):
            self.refresh_in_background(asset_class)
        return run

    def ensure_fresh(self, asset_class: str, now: datetime | None = None, *, block: bool = True) -> ModelRun | None:
        """Worker path: refresh synchronously when stale (a worker can afford minutes; an API call can't).

        Double-checked: staleness is re-read after taking the market's build
        lock, so a caller that waited for another thread's build doesn't build
        again. ``block=False`` (the trading loop) returns the previous run
        instead of waiting minutes when another thread is already building.
        """
        run = self.latest_run(asset_class)
        if not self.is_stale(run, now):
            return run
        lock = _BUILD_LOCKS[asset_class]
        if not lock.acquire(blocking=block or run is None):
            return run
        try:
            run = self.latest_run(asset_class)
            if not self.is_stale(run, now):
                return run  # someone else built it while we waited
            try:
                return self.refresh(asset_class, now)
            except Exception as exc:
                log.exception("model refresh failed for %s; using the previous run", asset_class)
                _LAST_ERROR[asset_class] = str(exc) or type(exc).__name__
                return run
        finally:
            lock.release()

    def status(self, asset_class: str, kind: str = "picks", *, db: Session | None = None) -> dict:
        """The API payload: the stored result plus run metadata (refreshing in the background if stale)."""
        _check_class(asset_class)
        run = self.latest_run(asset_class, kind, db)
        stale = self.is_stale(run)
        if stale and self.settings.model_refresh_in_api:
            self.refresh_in_background(asset_class)
        meta = {"asset_class": asset_class, "running": self.is_running(asset_class), "stale": stale,
                "run_id": run.id if run else None,
                "created_at": _aware(run.created_at).isoformat() if run else None,
                "error": self.last_error(asset_class)}
        if run is None:
            empty = ({"as_of": None, "model_used": None, "skill": False, "universe_size": 0, "models": [],
                      "track_record": {}, "picks": []} if kind == "picks"
                     else {"as_of": None, "curve": [], "metrics": {}, "benchmark_metrics": {}, "notes": []})
            return {**empty, **meta, "message": "The model is being built for the first time by the background "
                                               "worker; this takes a few minutes. Check back shortly."}
        return {**(run.result or {}), **meta}


# =============================================================================
# Auto-traders
# =============================================================================
def holdings_qty(holdings: Mapping | None) -> dict[str, float]:
    """``AutoTrader.holdings`` as ``{symbol: qty}`` (tolerates ``{symbol: {"qty": ..}}``)."""
    out: dict[str, float] = {}
    for sym, v in (holdings or {}).items():
        qty = v.get("qty") if isinstance(v, Mapping) else v
        try:
            q = float(qty)
        except (TypeError, ValueError):
            continue
        if math.isfinite(q) and q > 1e-12:
            out[normalize_symbol(sym)] = q
    return out


def _busdays_between(a: date, b: date) -> int:
    return int(np.busday_count(a, b))


def is_due(trader: AutoTrader, now: datetime) -> bool:
    """Never rebalanced, or ``rebalance_days`` have passed (trading days for stocks, calendar days for crypto).

    A small slack (two hours) keeps a worker that wakes on a fixed schedule
    from drifting a whole period late.
    """
    last = _aware(trader.last_rebalanced_at)
    if last is None:
        return True
    days = AutoTraderSettings.model_validate(trader.settings).rebalance_days
    if trader.asset_class == "stocks":
        from ..practice.live import NEW_YORK

        return _busdays_between(last.astimezone(NEW_YORK).date(), now.astimezone(NEW_YORK).date()) >= days
    return now - last >= timedelta(days=days) - timedelta(hours=2)


class AutoTraderService:
    def __init__(self, db: Session, settings: Settings, user: User, *, broker: BrokerProvider | None = None,
                 universe=None, models: ModelService | None = None) -> None:
        self.db, self.settings, self.user = db, settings, user
        self._broker = broker
        self._universe = universe
        self.models = models or ModelService(settings, universe=universe)

    @property
    def universe(self):
        self._universe = _universe(self.settings, self._universe)
        return self._universe

    @property
    def broker(self) -> BrokerProvider:
        if self._broker is None:
            self._broker = broker_for_user(self.db, self.user, self.settings)
        return self._broker

    @property
    def entitled(self) -> bool:
        """Auto-traders run on the ML models, so they need a plan with ML signals (or the master account)."""
        return bool(self.user.is_master or get_tier(self.user.tier).ml_signals)

    def require_entitled(self) -> None:
        if not self.entitled:
            raise AutoTraderError("AI auto-traders need the Pro or Elite plan", 403)

    # -- CRUD ----------------------------------------------------------------
    def list(self, asset_class: str | None = None) -> list[AutoTrader]:
        stmt = select(AutoTrader).where(AutoTrader.user_id == self.user.id)
        if asset_class:
            stmt = stmt.where(AutoTrader.asset_class == _check_class(asset_class))
        return list(self.db.scalars(stmt.order_by(AutoTrader.created_at.desc())))

    def get(self, trader_id: str) -> AutoTrader:
        t = self.db.get(AutoTrader, trader_id)
        if t is None or t.user_id != self.user.id:
            raise AutoTraderError("Auto-trader not found", 404)
        return t

    def _current(self, asset_class: str) -> AutoTrader | None:
        return self.db.scalars(select(AutoTrader).where(
            AutoTrader.user_id == self.user.id, AutoTrader.asset_class == asset_class,
            AutoTrader.status.in_(("active", "paused")))).first()

    def _validate_settings(self, asset_class: str, s: AutoTraderSettings) -> AutoTraderSettings:
        from ..ingestion.types import AssetClass, asset_class_for

        want = AssetClass.CRYPTO if asset_class == "crypto" else AssetClass.EQUITY
        wrong = [x for x in s.exclude if asset_class_for(x) is not want]
        if wrong:
            raise AutoTraderError(f"These aren't {asset_class}: {', '.join(wrong)}", 400)
        if asset_class == "crypto" and not self.settings.flag_crypto_trading:
            raise AutoTraderError("Crypto trading is not enabled yet", 403)
        return s

    def start(self, asset_class: str, settings: AutoTraderSettings, now: datetime | None = None) -> dict:
        """Create the user's trader for ``asset_class`` and invest right away if the model is ready.

        One live trader per user per asset class: two AI books trading the
        same picks in one account would just fight over the same positions.
        """
        _check_class(asset_class)
        self.require_entitled()
        settings = self._validate_settings(asset_class, settings)
        if self._current(asset_class) is not None:
            raise AutoTraderError(f"You already have a {asset_class} auto-trader; change its settings or stop it "
                                  "first", 409)
        now = now or datetime.now(timezone.utc)
        # Data first (no writes on this session yet; see module docstring).
        prepared = self._prepare(asset_class, settings, {}, now)
        account = self.broker.get_account()
        if settings.allocation > account.equity + 1e-6:
            raise AutoTraderError(f"Allocation ${settings.allocation:,.0f} is more than the account's equity "
                                  f"(${account.equity:,.0f})", 400)
        trader = AutoTrader(user_id=self.user.id, asset_class=asset_class, status="active",
                            settings=settings.model_dump(mode="json"), holdings={},
                            started_value=float(settings.allocation), created_at=now)
        self.db.add(trader)
        self.db.flush()
        result = self._execute(trader, prepared, now)
        return {"trader": trader, **result}

    def update_settings(self, trader: AutoTrader, settings: AutoTraderSettings) -> AutoTrader:
        """Replace the settings; they take effect at the next rebalance (or call rebalance now)."""
        if trader.status == "stopped":
            raise AutoTraderError("This auto-trader is stopped; start a new one instead", 409)
        trader.settings = self._validate_settings(trader.asset_class, settings).model_dump(mode="json")
        self.db.flush()
        return trader

    def pause(self, trader: AutoTrader) -> AutoTrader:
        """Stop trading but keep the positions (resume picks up where it left off)."""
        if trader.status == "stopped":
            raise AutoTraderError("This auto-trader is stopped", 409)
        trader.status = "paused"
        self.db.flush()
        return trader

    def resume(self, trader: AutoTrader) -> AutoTrader:
        if trader.status == "stopped":
            raise AutoTraderError("This auto-trader is stopped; start a new one instead", 409)
        self.require_entitled()
        trader.status = "active"
        self.db.flush()
        return trader

    # -- rebalancing -----------------------------------------------------------
    def _vols(self, asset_class: str, symbols: list[str], now: datetime) -> dict[str, float | None]:
        if not symbols:
            return {}
        panel = self.universe.daily_panel(symbols, now - LIVE_HISTORY, now)
        fn = vol_fn_for(asset_class, self.settings.vol_model)
        out: dict[str, float | None] = {}
        for s in symbols:
            df = panel.get(s)
            if df is None or df.empty:
                out[s] = None
                continue
            v = fn(df).dropna()
            out[s] = float(v.iloc[-1]) if len(v) else None
        return out

    def _live_regime(self, run_result: Mapping, now: datetime) -> dict | None:
        """Today's Bitcoin trend regime from fresh bars; the stored one if that fails."""
        stored = run_result.get("regime")
        try:
            from ..ml.crypto import regime

            btc = BENCHMARK["crypto"]
            panel = self.universe.daily_panel([btc], now - timedelta(days=200), now)
            if btc in panel and not panel[btc].empty:
                live = regime({btc: panel[btc]})
                if live.get("as_of"):
                    return live
        except Exception as exc:
            log.warning("live crypto regime unavailable: %s", exc)
        return dict(stored) if isinstance(stored, Mapping) else None

    def _prepare(self, asset_class: str, settings: AutoTraderSettings, holdings: Mapping[str, float],
                 now: datetime) -> dict:
        """Everything a rebalance needs from the outside world (no DB writes on ``self.db``)."""
        run = self.models.latest(asset_class, db=self.db, now=now)
        if run is None:
            return {"ready": False, "message": "The model is being built for the first time (a few minutes). "
                                               "The auto-trader will invest at its next check."}
        result = run.result or {}
        picks = [p for p in result.get("picks") or [] if isinstance(p, Mapping) and p.get("symbol")]
        if result.get("model_used") == "index":
            # No model has shown skill: hold the benchmark instead of trading
            # rankings that haven't beaten it (see ModelService.choose_mode).
            bench = result.get("index_symbol") or BENCHMARK[asset_class]
            picks = [{"symbol": bench, "name": result.get("index_name") or bench, "rank": 1, "percentile": 100.0,
                      "score": None, "is_index": True, "drivers": []}]
        excluded = set(settings.exclude)
        cands = [p for p in sorted(picks, key=lambda p: p.get("rank") or 10**9)
                 if p["symbol"] not in excluded and (p.get("percentile") is None
                                                     or float(p["percentile"]) >= MIN_PERCENTILE)]
        cands = cands[:settings.max_positions + CANDIDATE_BUFFER]
        cand_syms = [str(p["symbol"]) for p in cands]
        held = list(holdings)
        vols = self._vols(asset_class, cand_syms, now)
        prices = self.universe.latest_prices(list(dict.fromkeys([*cand_syms, *held])))
        regime = self._live_regime(result, now) if asset_class == "crypto" else None
        plan = build_portfolio(cands, vols, settings, asset_class, regime=regime, prices=prices)
        return {"ready": True, "run_id": run.id, "model": {"as_of": result.get("as_of"),
                                                          "model_used": result.get("model_used"),
                                                          "skill": result.get("skill")},
                "plan": plan, "prices": prices, "regime": regime, "settings": settings,
                "stale": self.models.is_stale(run, now)}

    def rebalance(self, trader: AutoTrader, now: datetime | None = None) -> dict:
        """Bring the trader's holdings to today's target weights (see module docstring)."""
        if trader.status != "active":
            raise AutoTraderError(f"This auto-trader is {trader.status}; resume it first", 409)
        self.require_entitled()
        now = now or datetime.now(timezone.utc)
        settings = AutoTraderSettings.model_validate(trader.settings)
        prepared = self._prepare(trader.asset_class, settings, holdings_qty(trader.holdings), now)
        return self._execute(trader, prepared, now)

    def _limits(self, settings: AutoTraderSettings, budget: float, equity: float,
                max_weight: float | None = None) -> RiskLimits:
        tier = get_tier(self.user.tier)
        # The plan already caps each holding at max_position_pct of the *budget*
        # (or, in index mode, holds one fund at up to 100%: ``max_weight``); the
        # risk layer re-checks against the whole account with 2 points of slack
        # for price moves between planning and filling.
        per_holding = max(settings.max_position_pct, max_weight or 0.0)
        cap = min(1.0, per_holding * budget / max(equity, 1e-9) + 0.02)
        return RiskLimits(
            max_position_pct=cap, allow_short=False, crypto_enabled=self.settings.flag_crypto_trading,
            live_trading_allowed=self.settings.flag_live_trading and (tier.live_trading or self.user.is_master),
            kill_switch=self.settings.trading_kill_switch, user_halted=self.user.trading_halted,
        )

    def _day_pnl_pct(self, equity: float, now: datetime) -> float:
        """Account P&L today vs the last snapshot before midnight UTC (same rule as TradingService)."""
        midnight = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        prior = self.db.scalar(select(EquitySnapshot).where(EquitySnapshot.user_id == self.user.id,
                                                            EquitySnapshot.created_at < midnight)
                               .order_by(EquitySnapshot.created_at.desc()))
        return equity / prior.equity - 1.0 if prior and prior.equity > 0 else 0.0

    def _execute(self, trader: AutoTrader, prepared: dict, now: datetime) -> dict:
        """Diff targets vs own holdings, run risk checks, send orders, record everything."""
        if not prepared.get("ready"):
            return {"orders": [], "plan": None, "budget": None, "message": prepared["message"], "model": None}
        cls = trader.asset_class
        settings: AutoTraderSettings = prepared["settings"]
        plan: PortfolioPlan = prepared["plan"]
        prices: dict[str, float] = dict(prepared["prices"])
        broker = self.broker
        account, positions = broker.get_account(), broker.get_positions()
        at_broker = {normalize_symbol(p.symbol): p.qty for p in positions}
        notes = list(plan.notes)

        # Reconcile: never claim more than the broker holds.
        own = holdings_qty(trader.holdings)
        for s, q in list(own.items()):
            have = max(at_broker.get(s, 0.0), 0.0)
            if have + 1e-9 < q:
                notes.append(f"{s}: the account holds {have:g}, not {q:g}; the difference was sold outside the "
                             "auto-trader.")
                own[s] = have
                if have <= 1e-12:
                    own.pop(s)

        own_value = sum(q * prices.get(s, 0.0) for s, q in own.items())
        budget = min(float(settings.allocation), own_value + max(account.cash, 0.0))
        if budget + 1e-6 < settings.allocation:
            notes.append(f"Only ${budget:,.0f} of the ${settings.allocation:,.0f} allocation can be funded from the "
                         "account's cash; the plan is scaled to that (no margin).")
        target_qty = {t.symbol: floor_qty(t.weight * budget / prices[t.symbol], cls)
                      for t in plan.targets if prices.get(t.symbol)}
        band = max(MIN_ORDER, REBALANCE_BAND * budget)
        orders: list[OrderRequest] = []
        why: dict[tuple[str, str], str] = {}
        ranks = {t.symbol: t.rank for t in plan.targets}
        for s in sorted(set(own) | set(target_qty)):
            price = prices.get(s)
            if not price:
                if s in own:
                    notes.append(f"{s}: no current price, so it was left as is.")
                continue
            have, want = own.get(s, 0.0), target_qty.get(s, 0.0)
            diff = want - have
            if s not in target_qty:
                # Exit: sell exactly what we own (already capped at the broker's qty above).
                qty = min(round(have, QTY_DIGITS[cls]), have)
                if qty * price >= MIN_ORDER:
                    orders.append(OrderRequest(s, qty, "sell"))
                    why[(s, "sell")] = "auto-trader: no longer a top pick" if s not in settings.exclude \
                        else "auto-trader: excluded by you"
                continue
            if have > 0 and abs(diff) * price < band:
                continue  # inside the no-trade band
            qty = floor_qty(abs(diff), cls)
            if qty * price < MIN_ORDER:
                continue
            side = "buy" if diff > 0 else "sell"
            orders.append(OrderRequest(s, qty, side))
            rank = ranks.get(s)
            if prepared["model"].get("model_used") == "index":
                why[(s, side)] = (f"auto-trader: hold {s} (index mode: no model has beaten it yet)" if side == "buy"
                                  else f"auto-trader: resize {s} to the risk target")
            else:
                why[(s, side)] = (f"auto-trader: {'new' if have <= 0 else 'add to'} #{rank} pick" if side == "buy"
                                  else f"auto-trader: trim #{rank} pick to its target weight")

        records: list[OrderRecord] = []
        if orders:
            orders.sort(key=lambda o: o.side != "sell")  # sells first: they free cash for the buys
            plan_max = max((t.weight for t in prepared["plan"].targets), default=0.0)
            limits = self._limits(settings, budget, account.equity, max_weight=plan_max)
            decisions = check_orders(orders, account, positions, prices, limits, broker_is_paper=broker.is_paper,
                                     day_pnl_pct=self._day_pnl_pct(account.equity, now))
            for d in decisions:
                o = d.order
                reason = why[(o.symbol, o.side)]
                rec = OrderRecord(user_id=self.user.id, strategy_id=trader.id, broker=broker.name, symbol=o.symbol,
                                  side=o.side, qty=o.qty, notional=o.qty * prices[o.symbol], status="rejected",
                                  reason=f"{reason}; rejected: {d.reason}" if not d.approved else reason)
                if d.approved:
                    try:
                        res = broker.submit_order(o)
                    except BrokerError as exc:
                        rec.status, rec.reason = "error", f"{reason}; broker error: {exc}"
                    else:
                        # Real brokers may report a market order as accepted before
                        # it fills; assume it fills at about the latest price. The
                        # next rebalance reconciles against the broker's holding.
                        fill_qty = res.filled_qty or o.qty
                        fill_price = res.filled_avg_price or prices[o.symbol]
                        rec.status, rec.broker_order_id = res.status, res.id
                        rec.qty, rec.notional = fill_qty, fill_qty * fill_price
                        signed = fill_qty if o.side == "buy" else -fill_qty
                        own[o.symbol] = own.get(o.symbol, 0.0) + signed
                self.db.add(rec)
                records.append(rec)
        trader.holdings = {s: round(q, QTY_DIGITS[cls]) for s, q in own.items() if q > 1e-9}
        trader.last_rebalanced_at = now
        self.db.flush()
        ok = [r for r in records if r.status not in FAILED]
        failed = len(records) - len(ok)
        msg = (f"Placed {len(ok)} order{'s' if len(ok) != 1 else ''}" if ok else "No trades needed")
        if failed:
            msg += f"; {failed} rejected or failed (see activity)"
        if cls == "stocks" and not broker.is_paper and not _market_open(cls, now):
            msg += ". The market is closed, so stock orders fill at the next open"
        return {"orders": records, "plan": plan.to_dict(), "budget": round(budget, 2), "notes": notes,
                "message": msg + ".", "model": prepared["model"], "regime": prepared.get("regime"),
                "model_stale": prepared.get("stale", False)}

    def stop(self, trader: AutoTrader, now: datetime | None = None) -> dict:
        """Sell everything this trader owns (through the risk checks) and stop it for good.

        Sells reduce risk, so they pass every check except the kill switches
        and the live-trading gate. Anything that couldn't be sold stays in
        ``holdings`` so the portfolio page still shows who owns it.
        """
        if trader.status == "stopped":
            raise AutoTraderError("This auto-trader is already stopped", 409)
        now = now or datetime.now(timezone.utc)
        cls = trader.asset_class
        own = holdings_qty(trader.holdings)
        prices = self.universe.latest_prices(list(own)) if own else {}
        broker = self.broker
        account, positions = broker.get_account(), broker.get_positions()
        at_broker = {normalize_symbol(p.symbol): p.qty for p in positions}
        orders = []
        for s, q in sorted(own.items()):
            qty = min(q, max(at_broker.get(s, 0.0), 0.0))
            if qty <= 1e-12:
                own.pop(s)
                continue
            own[s] = qty
            if prices.get(s):
                orders.append(OrderRequest(s, qty, "sell"))
        records: list[OrderRecord] = []
        if orders:
            settings = AutoTraderSettings.model_validate(trader.settings)
            decisions = check_orders(orders, account, positions, prices,
                                     self._limits(settings, settings.allocation, account.equity),
                                     broker_is_paper=broker.is_paper,
                                     day_pnl_pct=self._day_pnl_pct(account.equity, now))
            for d in decisions:
                o = d.order
                rec = OrderRecord(user_id=self.user.id, strategy_id=trader.id, broker=broker.name, symbol=o.symbol,
                                  side="sell", qty=o.qty, notional=o.qty * prices[o.symbol], status="rejected",
                                  reason="auto-trader stopped" if d.approved
                                  else f"auto-trader stopped; rejected: {d.reason}")
                if d.approved:
                    try:
                        res = broker.submit_order(o)
                    except BrokerError as exc:
                        rec.status, rec.reason = "error", f"auto-trader stopped; broker error: {exc}"
                    else:
                        fill_qty = res.filled_qty or o.qty
                        rec.status, rec.broker_order_id = res.status, res.id
                        rec.qty, rec.notional = fill_qty, fill_qty * (res.filled_avg_price or prices[o.symbol])
                        own[o.symbol] = own.get(o.symbol, 0.0) - fill_qty
                self.db.add(rec)
                records.append(rec)
        trader.holdings = {s: round(q, QTY_DIGITS[cls]) for s, q in own.items() if q > 1e-9}
        trader.status = "stopped"
        self.db.flush()
        left = sorted(trader.holdings)
        msg = f"Stopped. Sold {sum(r.status not in FAILED for r in records)} position(s)."
        if left:
            msg += f" Could not sell {', '.join(left)}; they are still in your account (see activity)."
        return {"orders": records, "message": msg}

    # -- JSON ------------------------------------------------------------------
    def _orders(self, trader_id: str) -> list[OrderRecord]:
        return list(self.db.scalars(select(OrderRecord).where(OrderRecord.user_id == self.user.id,
                                                              OrderRecord.strategy_id == trader_id)
                                    .order_by(OrderRecord.created_at, OrderRecord.id)))

    def trader_json(self, trader: AutoTrader, prices: Mapping[str, float] | None = None,
                    picks: Mapping[str, Mapping] | None = None, orders: Iterable[OrderRecord] | None = None) -> dict:
        """Spec trader JSON, valued at the latest prices (see module docstring for the P&L method)."""
        held = holdings_qty(trader.holdings)
        if prices is None:
            try:
                prices = self.universe.latest_prices(list(held)) if held else {}
            except Exception as exc:
                log.warning("prices unavailable for trader %s: %s", trader.id, exc)
                prices = {}
        if picks is None:
            picks = picks_by_symbol(self.models.latest_run(trader.asset_class, db=self.db))
        orders = list(orders) if orders is not None else self._orders(trader.id)
        cost, flow = _average_costs(orders)
        rows, total = [], 0.0
        for s, q in sorted(held.items()):
            p = prices.get(s)
            v = q * p if p else None
            total += v or 0.0
            avg = cost.get(s)
            pk = picks.get(s) or {}
            rows.append({"symbol": s, "qty": q, "price": p, "value": round(v, 2) if v is not None else None,
                         "weight": None, "avg_cost": round(avg, 6) if avg else None,
                         "pnl": round(q * (p - avg), 2) if p and avg else None,
                         "rank": pk.get("rank"), "percentile": pk.get("percentile"),
                         "drivers": pk.get("drivers") or []})
        for r in rows:
            r["weight"] = round(r["value"] / total, 4) if total and r["value"] is not None else None
        rows.sort(key=lambda r: -(r["value"] or 0.0))
        pnl = total + flow
        started = float(trader.started_value or 0.0)
        s = AutoTraderSettings.model_validate(trader.settings)
        last = _aware(trader.last_rebalanced_at)
        return {
            "id": trader.id, "asset_class": trader.asset_class, "status": trader.status,
            "settings": trader.settings, "holdings": rows, "value": round(total, 2),
            "cash": round(started + flow, 2), "equity": round(started + pnl, 2), "started_value": started,
            "pnl": round(pnl, 2), "pnl_pct": round(pnl / started * 100, 2) if started else None,
            "vol_target": VOL_TARGET[trader.asset_class][s.risk_level],
            "created_at": _aware(trader.created_at).isoformat() if trader.created_at else None,
            "last_rebalanced_at": last.isoformat() if last else None,
            "next_rebalance_due": trader.status == "active" and is_due(trader, datetime.now(timezone.utc)),
        }


def picks_by_symbol(run: ModelRun | None) -> dict[str, Mapping]:
    if run is None:
        return {}
    return {str(p["symbol"]): p for p in (run.result or {}).get("picks") or [] if isinstance(p, Mapping)
            and p.get("symbol")}


def _average_costs(orders: Iterable[OrderRecord]) -> tuple[dict[str, float], float]:
    """Average cost per symbol and net cash flow (sells - buys) from a trader's non-failed orders.

    Average-cost method (the usual retail broker convention): buys move
    the average, sells don't, and a position that goes to zero starts over.
    """
    qty: dict[str, float] = {}
    avg: dict[str, float] = {}
    flow = 0.0
    for o in orders:
        if o.status in FAILED or o.qty <= 0:
            continue
        s = normalize_symbol(o.symbol)
        price = o.notional / o.qty
        if o.side == "buy":
            q0 = qty.get(s, 0.0)
            avg[s] = (avg.get(s, 0.0) * q0 + price * o.qty) / (q0 + o.qty)
            qty[s] = q0 + o.qty
            flow -= o.notional
        else:
            qty[s] = max(qty.get(s, 0.0) - o.qty, 0.0)
            flow += o.notional
            if qty[s] <= 1e-9:
                avg.pop(s, None)
    return avg, flow


def _market_open(asset_class: str, now: datetime) -> bool:
    from ..practice.live import market_open

    return market_open(asset_class, now)


def run_due_autotraders(now: datetime | None = None, settings: Settings | None = None, *,
                        models: ModelService | None = None, universe=None) -> int:
    """Worker entry point: rebalance every active auto-trader that is due. Returns how many ran.

    Stocks trade only while the US market is open (weekdays 9:30-16:00 New
    York); crypto any time. The model is refreshed *synchronously* first when
    stale, because a worker can afford the minutes and a rebalance on a
    week-old ranking would be wrong. Each trader runs in its own transaction.
    """
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    models = models or ModelService(settings, universe=universe)
    with session_scope() as db:
        due = [(t.id, t.asset_class) for t in db.scalars(select(AutoTrader).where(AutoTrader.status == "active"))
               if _market_open(t.asset_class, now) and is_due(t, now)]
    for cls in sorted({c for _, c in due}):
        # Normally the worker's model thread keeps runs fresh; don't wait for it
        # here (practice plans run after this) unless there is no run at all.
        models.ensure_fresh(cls, now, block=False)
    done = 0
    for trader_id, _ in due:
        try:
            with session_scope() as db:
                trader = db.get(AutoTrader, trader_id)
                if trader is None or trader.status != "active":
                    continue
                user = db.get(User, trader.user_id)
                svc = AutoTraderService(db, settings, user, universe=universe, models=models)
                if not svc.entitled:
                    trader.status = "paused"  # plan downgraded: stop trading, keep the positions
                    log.info("auto-trader %s paused: user's plan no longer includes ML", trader_id)
                    continue
                result = svc.rebalance(trader, now)
                log.info("auto-trader %s (%s): %s", trader_id, trader.asset_class, result["message"])
                done += 1
        except Exception:
            log.exception("auto-trader rebalance failed for %s", trader_id)
    return done


__all__ = [
    "AutoTraderError", "AutoTraderService", "BENCHMARK", "INDEX_ETFS", "ModelService", "floor_qty", "holdings_qty",
    "is_due", "run_due_autotraders", "vol_fn_for",
]
