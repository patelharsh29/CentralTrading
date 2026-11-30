"""Trading service: strategies, backtests, and live (paper) rebalancing.

    prompt --LLM--> StrategySpec --code--> EngineConfig
    bars + decayed sentiment (+ walk-forward ML signal) --C++ engine--> metrics & targets
    targets --diff vs broker positions--> orders --risk.check_orders--> broker

The same engine run powers both backtests and live rebalancing, so live
behaviour can't drift from what was backtested.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.service import AccountError
from ..accounts.tiers import get_tier
from ..brokers import BrokerError, BrokerProvider, OrderRequest, broker_for_user
from ..config import Settings
from ..engine_client import EngineClient
from ..ingestion.types import AssetClass, asset_class_for
from ..risk import RiskLimits, check_orders
from ..signals.service import SignalService
from ..signals.validation import deflated_sharpe
from .models import BacktestRun, EquitySnapshot, OrderRecord, Strategy, Transfer
from .strategy import StrategySpec, engine_config, parse_strategy

log = logging.getLogger(__name__)
WARMUP = timedelta(days=420)  # longest lookbacks (252-day TSMOM, 200-day SMA) plus vol estimation


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()


class TradingService:
    def __init__(self, db: Session, settings: Settings, user: User, signals: SignalService | None = None,
                 engine: EngineClient | None = None) -> None:
        self.db, self.settings, self.user = db, settings, user
        self.signals = signals or SignalService(settings)
        self.engine = engine or EngineClient()
        self.prediction_gate: dict | None = None  # status of the ML skill gate from the last data load

    # -- strategies ------------------------------------------------------------
    def get(self, strategy_id: str) -> Strategy:
        s = self.db.get(Strategy, strategy_id)
        if s is None or s.user_id != self.user.id:
            raise LookupError("Strategy not found")
        return s

    def list(self) -> list[Strategy]:
        return list(self.db.scalars(select(Strategy).where(Strategy.user_id == self.user.id).order_by(Strategy.created_at.desc())))

    def create(self, prompt: str, name: str | None = None) -> tuple[Strategy, str]:
        tier = get_tier(self.user.tier)
        count = self.db.scalar(select(func.count()).select_from(Strategy).where(Strategy.user_id == self.user.id)) or 0
        if tier.max_strategies is not None and count >= tier.max_strategies and not self.user.is_master:
            raise AccountError(f"The {tier.name} plan includes {tier.max_strategies} strategy(ies) - upgrade for more", 403)
        spec, parser = parse_strategy(prompt, self.settings)
        self._check_entitlements(spec)
        strategy = Strategy(user_id=self.user.id, name=name or spec.name, prompt=prompt, spec=spec.model_dump())
        self.db.add(strategy)
        self.db.flush()
        return strategy, parser

    def update_spec(self, strategy: Strategy, spec: StrategySpec) -> Strategy:
        self._check_entitlements(spec)
        strategy.spec = spec.model_dump()
        return strategy

    def _check_entitlements(self, spec: StrategySpec) -> None:
        if spec.use_ml and not get_tier(self.user.tier).ml_signals and not self.user.is_master:
            spec.use_ml = False  # downgrade gracefully instead of refusing the whole strategy
            if spec.style in ("ml", "prediction"):
                spec.style = "trend"
        if AssetClass.CRYPTO in spec.asset_classes and not self.settings.flag_crypto_trading:
            raise AccountError("Crypto trading is coming soon", 403)

    # -- data ----------------------------------------------------------------
    def _frames(self, spec: StrategySpec, start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
        frames = self.signals.frames(spec.symbols, start, end, with_sentiment=spec.use_sentiment)
        if not frames:
            raise AccountError("No market data for these symbols", 422)
        self.prediction_gate = None
        if spec.use_ml:
            signals, self.prediction_gate = self.signals.walk_forward(frames)
            for symbol, series in signals.items():
                # NaN stays NaN: no trusted prediction -> the engine gives it no vote.
                frames[symbol]["signal"] = series.reindex(frames[symbol].index)
        if self.settings.vol_model == "har":
            # Size positions with a HAR-RV volatility forecast (Corsi 2009) instead
            # of the engine's EWMA: it forecasts next month's vol, the period the
            # position is held, rather than extrapolating the last few weeks.
            # HAR needs ~2 years of history before its first fit, more than the
            # backtest warm-up (and far more than a live rebalance loads), so the
            # model is run on a longer history and then aligned to these bars.
            # Every forecast still uses only data up to its own bar.
            from ..ingestion.storage import bars_to_frame
            from ..risk.vol_sizing import HISTORY_DAYS, har_vol_series

            # Same annualisation the engine de-annualises with (365 only for crypto-only books).
            periods_per_year = engine_config(spec).periods_per_year
            ingestion = getattr(self.signals, "ingestion", None)
            for symbol, frame in frames.items():
                history = frame
                if ingestion is not None:
                    try:
                        longer = bars_to_frame(ingestion.get_bars(symbol, start - timedelta(days=HISTORY_DAYS), end))
                        if len(longer) > len(frame):
                            history = longer
                    except Exception as exc:  # more history is an enhancement; EWMA covers the gap
                        log.warning("vol-model history unavailable for %s: %s", symbol, exc)
                vol = har_vol_series(history, periods_per_year=periods_per_year)
                # NaN (no forecast yet) -> the engine falls back to its EWMA estimate.
                frame["vol"] = vol.reindex(frame.index)
        return frames

    # -- backtests -------------------------------------------------------------
    def backtest(self, strategy: Strategy, years: int = 3, capital: float = 100_000.0) -> dict:
        spec = StrategySpec(**strategy.spec)
        cfg = engine_config(spec, capital)
        end = datetime.now(timezone.utc)
        result = self.engine.backtest(self._frames(spec, end - timedelta(days=365 * years) - WARMUP, end), cfg)
        strategy.backtest_count += 1
        curve = [{**p, "date": _iso(p["ts"])} for p in result["equity_curve"]]
        returns = pd.Series([p["equity"] for p in curve]).pct_change().dropna()
        payload = {
            **result,
            "equity_curve": curve,
            "trades": [{**t, "entry_date": _iso(t["entry_ts"]), "exit_date": _iso(t["exit_ts"])} for t in result["trades"][-200:]],
            "events": [{**e, "date": _iso(e["ts"])} for e in result["events"]],
            "deflated_sharpe": round(deflated_sharpe(returns, max(1, strategy.backtest_count)), 4),
            "prediction_gate": self.prediction_gate,
            "trials": strategy.backtest_count,
            "rules": cfg.rules,
            "spec": spec.model_dump(),
            "period": {"start": curve[0]["date"] if curve else None, "end": curve[-1]["date"] if curve else None},
        }
        run = BacktestRun(strategy_id=strategy.id, user_id=self.user.id, result=payload)
        self.db.add(run)
        self.db.flush()
        payload["id"] = run.id
        return payload

    # -- live (paper by default) ---------------------------------------------
    def broker(self) -> BrokerProvider:
        return broker_for_user(self.db, self.user, self.settings)

    def account_summary(self) -> dict:
        broker = self.broker()
        account = broker.get_account()
        return {"broker": broker.name, "is_paper": broker.is_paper, "account": account.__dict__,
                "positions": [p.__dict__ for p in broker.get_positions()]}

    def _day_pnl_pct(self, equity: float) -> float:
        midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        prior = self.db.scalar(select(EquitySnapshot).where(
            EquitySnapshot.user_id == self.user.id, EquitySnapshot.created_at < midnight
        ).order_by(EquitySnapshot.created_at.desc()))
        return equity / prior.equity - 1.0 if prior and prior.equity > 0 else 0.0

    def record_equity(self, equity: float) -> None:
        net = self.db.scalar(select(func.coalesce(func.sum(Transfer.amount), 0.0)).where(
            Transfer.user_id == self.user.id, Transfer.direction == "deposit", Transfer.status == "completed")) or 0.0
        out = self.db.scalar(select(func.coalesce(func.sum(Transfer.amount), 0.0)).where(
            Transfer.user_id == self.user.id, Transfer.direction == "withdraw", Transfer.status == "completed")) or 0.0
        self.db.add(EquitySnapshot(user_id=self.user.id, equity=equity, net_deposits=net - out))

    def account_drawdown(self, equity: float) -> float:
        """Real-account drawdown from its peak, net of deposits and withdrawals."""
        snaps = list(self.db.scalars(select(EquitySnapshot).where(EquitySnapshot.user_id == self.user.id)))
        if not snaps:
            return 0.0
        latest_net = max(snaps, key=lambda s: s.created_at).net_deposits
        peak = max(s.equity - s.net_deposits for s in snaps)
        current = equity - latest_net
        return max(0.0, 1.0 - current / peak) if peak > 0 else 0.0

    def rebalance(self, strategy: Strategy) -> dict:
        spec = StrategySpec(**strategy.spec)
        broker = self.broker()
        account, positions = broker.get_account(), broker.get_positions()
        cfg = engine_config(spec, max(account.equity, 1.0), live=True)
        end = datetime.now(timezone.utc)
        result = self.engine.backtest(self._frames(spec, end - WARMUP - timedelta(days=120), end), cfg)
        targets = {t["symbol"]: t for t in result["targets"]}
        held = {p.symbol: p.qty for p in positions}
        prices = {s: t["price"] for s, t in targets.items()}

        # Live kill switch: based on the *real* account, and it doesn't resume
        # on its own. Flatten this strategy's holdings and pause it until the
        # user reviews and re-activates it.
        drawdown = self.account_drawdown(account.equity)
        kill = drawdown >= spec.max_drawdown_pct / 100.0
        if kill:
            strategy.status = "paused"
            result["halted"] = True

        orders: list[OrderRequest] = []
        for symbol, target in targets.items():
            if result.get("halted"):
                target = {**target, "weight": 0.0}  # kill switch: flatten
            price = prices[symbol]
            want = target["weight"] * account.equity / price if price > 0 else 0.0
            diff = want - held.get(symbol, 0.0)
            digits = 6 if asset_class_for(symbol) is AssetClass.CRYPTO else 4
            qty = round(abs(diff), digits)
            if qty * price >= 1.0:
                orders.append(OrderRequest(symbol, qty, "buy" if diff > 0 else "sell"))

        tier = get_tier(self.user.tier)
        limits = RiskLimits(
            max_position_pct=min(1.0, cfg.max_position_weight + 0.05), allow_short=spec.allow_short,
            crypto_enabled=self.settings.flag_crypto_trading,
            live_trading_allowed=self.settings.flag_live_trading and (tier.live_trading or self.user.is_master),
            kill_switch=self.settings.trading_kill_switch, user_halted=self.user.trading_halted,
        )
        # Sells first so they free up cash for the buys.
        orders.sort(key=lambda o: o.side != "sell")
        decisions = check_orders(orders, account, positions, prices, limits,
                                 broker_is_paper=broker.is_paper, day_pnl_pct=self._day_pnl_pct(account.equity))
        records = []
        for d in decisions:
            rec = OrderRecord(user_id=self.user.id, strategy_id=strategy.id, broker=broker.name, symbol=d.order.symbol,
                              side=d.order.side, qty=d.order.qty, notional=d.order.qty * prices.get(d.order.symbol, 0.0),
                              status="rejected", reason=d.reason or None)
            if d.approved:
                try:
                    res = broker.submit_order(d.order)
                    rec.status, rec.broker_order_id = res.status, res.id
                except BrokerError as exc:
                    rec.status, rec.reason = "error", str(exc)
            self.db.add(rec)
            records.append(rec)
        strategy.last_rebalanced_at = end
        self.db.flush()
        self.record_equity(broker.get_account().equity)
        return {"orders": records, "targets": result["targets"], "halted": result.get("halted", False),
                "kill_switch": {"tripped": kill, "account_drawdown": round(drawdown, 4),
                                "limit": spec.max_drawdown_pct / 100.0},
                "prediction_gate": self.prediction_gate}
