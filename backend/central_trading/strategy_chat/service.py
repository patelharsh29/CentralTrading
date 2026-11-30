"""Strategy chat: talk to a running strategy and adjust it mid-flight.

A user watching a practice strategy or an AI auto-trader wants to say
"add a 5% stop loss", "stop buying Tesla", "be more careful" or "why did
you buy this?" without opening a settings form. This module turns those
messages into one of two things:

* **an answer**, for questions, grounded in the strategy's live state
  (positions, prices, recent orders, the model's reasons for its picks);
* **a proposal**, for change requests: a complete new program or settings
  object plus a readable before/after diff. Nothing changes until the user
  taps *Apply* (``apply``). This is the same human-in-the-loop design as
  the practice compiler's readback: an LLM translates words into a typed
  object, deterministic code validates it, and a person confirms it before
  money moves.

Design choices, and why:

1. **Full replacement, not patches.** The LLM returns the *whole* new
   program/settings (reusing ``PROGRAM_JSON_SCHEMA`` and the
   ``AutoTraderSettings`` fields), and we compute the diff ourselves. A
   patch language would be one more thing for the model to get wrong; a
   full object is validated by the same pydantic models the executors use,
   so anything we store is something the executor can run.
2. **The diff is computed, not trusted.** ``changes`` shown to the user
   come from comparing old and new objects in code, so the card can't say
   "stop loss 5%" while the payload says 50%. The model only writes the
   one-line summary. A proposal whose computed diff is empty is dropped.
3. **Stale proposals are refused.** Each proposal stores a fingerprint of
   the program/settings it was made against. If the strategy changed in
   between (another proposal applied, the settings form edited), applying
   would silently undo that edit, so ``apply`` returns 409 instead.
4. **Offline still works.** With no LLM (tests, keyless deployments) a
   small deterministic parser handles the common commands (pause, resume,
   stop, exclude/include SYM, risk level, stop loss / take profit /
   trailing stop N%, sell at the peak, max positions, allocation, rebalance
   days) and otherwise says plainly that the assistant is offline.
5. **Context per turn, stable system prompt.** Live state is prepended to
   the newest user turn only (retrieval-augmented, as in ``chat.service``),
   so history stays clean and the system prompt is byte-stable for caching.

Units in the practice rule language: percentages are plain percent numbers
(``8`` means 8%), prices are dollars, windows are trading days.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.tiers import get_tier, model_for
from ..autotrader.models import AutoTrader, ModelRun
from ..autotrader.schemas import VOL_TARGET, AutoTraderSettings
from ..config import Settings
from ..ingestion.service import IngestionService
from ..ingestion.types import AssetClass, asset_class_for, normalize_symbol
from ..llm import LLMError, LLMMessage, LLMNotAvailableError, LLMProvider, get_llm
from ..practice.compiler import exit_text as _exit_sentence
from ..practice.compiler import finalize_program
from ..practice.compiler import trigger_text as _trigger_sentence
from ..practice.models import PracticeStrategy
from ..practice.program import Exit, Leg, Program, Size, Trigger, peak_rule_text
from ..practice.program_schema import PROGRAM_JSON_SCHEMA, program_from_llm
from ..practice.simulator import DEFAULT_WINDOW, RSI_PERIOD
from ..trading.models import OrderRecord
from .models import StrategyChatMessage, StrategyProposal

log = logging.getLogger(__name__)

TargetType = Literal["practice", "auto"]
TARGET_TYPES: tuple[str, ...] = ("practice", "auto")

HISTORY_LIMIT = 20  # chat turns of context sent to the model
RECENT_ORDERS = 15
TOP_PICKS_IN_CONTEXT = 15
MAX_CONTENT = 4000

PRACTICE_ACTIONS = ("pause", "resume", "none")
AUTO_ACTIONS = ("pause", "resume", "stop", "none")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class StrategyChatError(ValueError):
    """A request we understood but can't carry out; ``status`` is the HTTP code."""

    status = 400

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        if status is not None:
            self.status = status


class ProposalConflictError(StrategyChatError):
    status = 409


class ChatLimitError(StrategyChatError):
    status = 429


# ---------------------------------------------------------------------------
# Plain-English rule text (shared with the practice compiler)
# ---------------------------------------------------------------------------
# The sentences for each rule come from ``practice.compiler`` so the chat's
# diff lines use exactly the wording of the readback the user approved.
# Only the short size/entry phrases used inside diff lines live here.
def _money(v: float) -> str:
    return f"${v:,.0f}" if float(v).is_integer() else f"${v:,.2f}"


def _units(symbol: str) -> str:
    return "units" if asset_class_for(symbol) is AssetClass.CRYPTO else "shares"


def _defaults(rule: Trigger | Exit) -> Trigger | Exit:
    """Fill the window a stored rule may lack, so its sentence never says "None-day"."""
    if rule.window is None and (rule.type.startswith("rsi_") or "moving_average" in rule.type
                                or rule.type.endswith("_recent_high_pct") or rule.type.endswith("_recent_low_pct")):
        return rule.model_copy(update={"window": RSI_PERIOD if rule.type.startswith("rsi_") else DEFAULT_WINDOW})
    return rule


def trigger_text(t: Trigger) -> str:
    return _trigger_sentence(_defaults(t))


def exit_text(e: Exit) -> str:
    return _exit_sentence(_defaults(e))


def size_text(size: Size, symbol: str) -> str:
    if size.type == "dollars":
        return f"{_money(size.value)} of {symbol}"
    if size.type == "shares":
        return f"{size.value:g} {_units(symbol)} of {symbol}"
    return f"{size.value:g}% of available cash in {symbol}"


_EXIT_LABEL = {
    "take_profit_pct": "take profit", "stop_loss_pct": "stop loss", "trailing_stop_pct": "trailing stop",
    "sell_at_peak": "sell at the peak", "price_at_or_above": "sell-at-price target",
    "price_at_or_below": "sell-below-price floor", "after_days": "time limit", "on_or_after_date": "sell date",
    "below_moving_average": "moving-average exit", "rsi_above": "RSI exit",
    "drop_from_recent_high_pct": "pullback buy rule", "rise_from_recent_low_pct": "bounce buy rule",
}


def entry_text(leg: Leg) -> str:
    real = [t for t in leg.entry if t.type != "now"]
    return "right away" if not real else "when " + " and ".join(trigger_text(t) for t in real)

# ---------------------------------------------------------------------------
# Diffs (computed in code so the card always matches the payload)
# ---------------------------------------------------------------------------
def _dump(model) -> dict:
    return model.model_dump(mode="json", exclude_none=True)


def diff_programs(old: Program, new: Program, state: dict | None = None) -> list[str]:
    """Human-readable lines describing exactly how ``new`` differs from ``old``.

    ``state`` (live per-symbol status) adds the consequences a user would
    want to know: an exit change applies to a position already held; a size
    or entry change only matters for the next buy; removing a held leg
    leaves the position in the account, unmanaged.
    """
    state = state or {}
    old_legs = {leg.symbol: leg for leg in old.legs}
    new_legs = {leg.symbol: leg for leg in new.legs}
    lines: list[str] = []

    def held(sym: str) -> bool:
        return (state.get(sym) or {}).get("status") == "holding"

    for sym, leg in new_legs.items():
        if sym not in old_legs:
            lines.append(f"Add {sym}: buy {size_text(leg.size, sym)} {entry_text(leg)}.")
            lines += [f"  {sym}: {exit_text(e)}" for e in leg.exits]
    for sym in old_legs:
        if sym not in new_legs:
            line = f"Remove {sym} from the plan."
            if held(sym):
                qty = (state.get(sym) or {}).get("qty")
                line += (f" You hold {qty:g} {_units(sym)} now; they stay in your account and are no longer "
                         "managed by this strategy (sell them yourself if you want out).") if qty else (
                    " The position you hold stays in your account, no longer managed by this strategy.")
            lines.append(line)

    for sym, nleg in new_legs.items():
        oleg = old_legs.get(sym)
        if oleg is None:
            continue
        if _dump(oleg.size) != _dump(nleg.size):
            line = f"{sym} size: {size_text(oleg.size, sym)} -> {size_text(nleg.size, sym)}."
            if held(sym):
                line += " Applies to the next buy; the position you hold now is unchanged."
            lines.append(line)
        if [_dump(t) for t in oleg.entry] != [_dump(t) for t in nleg.entry]:
            line = f"{sym} buy rule: {entry_text(oleg)} -> {entry_text(nleg)}."
            if held(sym):
                line += " Applies to the next buy (already holding)."
            lines.append(line)
        lines += _diff_exits(sym, oleg.exits, nleg.exits, held(sym))
        if oleg.repeat != nleg.repeat:
            lines.append(f"{sym}: {'buy again after selling when the entry rule recurs' if nleg.repeat else 'buy only once (no repeat)'}.")
    return lines


def _diff_exits(sym: str, old: list[Exit], new: list[Exit], holding: bool) -> list[str]:
    lines: list[str] = []
    suffix = " Applies to the position you hold now." if holding else ""
    old_d, new_d = [_dump(e) for e in old], [_dump(e) for e in new]
    if old_d == new_d:
        return lines
    removed = [e for e, d in zip(old, old_d) if d not in new_d]
    added = [e for e, d in zip(new, new_d) if d not in old_d]
    # Pair a removed and an added exit of the same type as one "changed" line
    # ("stop loss: 10% -> 8%"), which is how a person thinks about the edit.
    for e_new in list(added):
        same = [e for e in removed if e.type == e_new.type]
        if len(same) == 1 and sum(1 for e in added if e.type == e_new.type) == 1:
            e_old = same[0]
            lines.append(f"{sym} {_EXIT_LABEL[e_new.type]}: {exit_text(e_old)} -> {exit_text(e_new)}.{suffix}")
            removed.remove(e_old)
            added.remove(e_new)
    lines += [f"{sym}: remove exit ({exit_text(e)}).{suffix}" for e in removed]
    lines += [f"{sym}: add exit ({exit_text(e)}).{suffix}" for e in added]
    return lines


_VOL_WORD = {"conservative": "careful", "moderate": "balanced", "aggressive": "aggressive"}


def diff_settings(asset_class: str, old: AutoTraderSettings, new: AutoTraderSettings,
                  holdings: dict[str, float] | None = None) -> list[str]:
    holdings = holdings or {}
    lines: list[str] = []
    if old.allocation != new.allocation:
        lines.append(f"Money to invest: {_money(old.allocation)} -> {_money(new.allocation)}.")
    if old.risk_level != new.risk_level:
        vt = VOL_TARGET[asset_class]
        lines.append(f"Risk level: {old.risk_level} -> {new.risk_level} (aims for about {vt[old.risk_level]:.0%} -> "
                     f"{vt[new.risk_level]:.0%} yearly ups and downs; positions are resized at the next rebalance).")
    if old.max_positions != new.max_positions:
        lines.append(f"Most holdings at once: {old.max_positions} -> {new.max_positions}.")
    if old.max_position_pct != new.max_position_pct:
        lines.append(f"Largest single holding: {old.max_position_pct:.0%} -> {new.max_position_pct:.0%} of the money.")
    for sym in sorted(set(new.exclude) - set(old.exclude)):
        line = f"Never buy {sym}."
        if holdings.get(sym):
            line += f" It's held now ({holdings[sym]:g} {_units(sym)}) and will be sold at the next rebalance."
        lines.append(line)
    for sym in sorted(set(old.exclude) - set(new.exclude)):
        lines.append(f"Allow {sym} again (the model may buy it if it ranks highly).")
    if old.rebalance_days != new.rebalance_days:
        lines.append(f"Rebalance every {old.rebalance_days} -> {new.rebalance_days} days.")
    return lines


def tiny_percent_warnings(program: Program) -> list[str]:
    """Percent rules are plain percents (8 = 8%). A value under 1 is legal but
    usually a fraction typed by mistake (0.08), so we flag it on the card."""
    return [f"Check {leg.symbol}: the {_EXIT_LABEL.get(r.type, r.type)} is only {r.value:g}% "
            f"(did you mean {r.value * 100:g}%?)"
            for leg in program.legs for r in [*leg.entry, *leg.exits]
            if r.type.endswith("_pct") and r.value is not None and r.value < 1]


def fingerprint(obj: Any) -> str:
    """Stable hash of a program/settings dict, used to detect stale proposals."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _holdings_qty(holdings: dict | None) -> dict[str, float]:
    """``AutoTrader.holdings`` is ``{symbol: qty}``; tolerate ``{symbol: {"qty": ..}}`` too."""
    out: dict[str, float] = {}
    for sym, v in (holdings or {}).items():
        qty = v.get("qty") if isinstance(v, dict) else v
        try:
            if qty and float(qty) != 0:
                out[sym] = float(qty)
        except (TypeError, ValueError):
            continue
    return out


# ---------------------------------------------------------------------------
# Deterministic command parser (offline mode, and fallback on LLM errors)
# ---------------------------------------------------------------------------
_NUM = r"(\d+(?:\.\d+)?)"
_PAUSE = re.compile(r"\b(pause|hold off|take a break|stop for now)\b", re.I)
_RESUME = re.compile(r"\b(resume|unpause|un-pause|start (?:it )?again|continue trading|keep going)\b", re.I)
# Deliberately narrow: "stop" alone or "stop it" is too ambiguous to map to
# selling everything, so it needs an explicit object.
_STOP = re.compile(r"\b(stop (?:the )?(?:auto[- ]?trader|trading|everything)|close (?:everything|all|it out)|"
                   r"sell everything|liquidate|shut (?:it )?down)\b", re.I)
_RISK = re.compile(r"\b(conservative|moderate|aggressive)\b", re.I)
_RISK_MORE = re.compile(r"\b(more (?:aggressive|risk)|riskier|take more risk)\b", re.I)
_RISK_LESS = re.compile(r"\b(less (?:aggressive|risk|risky)|safer|more (?:careful|conservative)|take less risk)\b", re.I)
_STOP_LOSS = re.compile(r"stop[- ]?loss(?:\s+(?:of|at|to))?\s+" + _NUM + r"\s*%|"
                        r"sell (?:it |them |everything )?if (?:it|they|the price) (?:drops?|falls?) (?:by )?" + _NUM + r"\s*%",
                        re.I)
_TAKE_PROFIT = re.compile(r"take[- ]?profits?(?:\s+(?:of|at|to))?\s+" + _NUM + r"\s*%|"
                          r"sell (?:it |them )?(?:when|if|once) (?:it'?s?|they'?re|it is) up " + _NUM + r"\s*%", re.I)
_TRAILING = re.compile(r"trailing[- ]?stop(?:[- ]?loss)?(?:\s+(?:of|at|to))?\s+" + _NUM + r"\s*%", re.I)
_REMOVE_EXIT = re.compile(r"\b(?:remove|drop|cancel|no|delete|get rid of)\s+(?:the\s+)?"
                          r"(stop[- ]?loss|take[- ]?profit|trailing[- ]?stop)\b", re.I)
_PEAK = re.compile(r"\b(?:sell|exit|get out)\b[^.?!]*\bpeak", re.I)
_MAX_POS = re.compile(r"(?:max(?:imum)?|at most|up to|no more than)\s+(\d{1,2})\s+(?:positions|holdings|stocks|coins|names)", re.I)
_ALLOCATION = re.compile(r"(?:allocation|invest|budget|use)\s+(?:to\s+|of\s+)?\$\s?([\d,]+(?:\.\d+)?)\s*(k|m)?\b", re.I)
_REBALANCE = re.compile(r"rebalance\s+every\s+(\d{1,2})\s+days?", re.I)
_EXCLUDE_KW = re.compile(r"\b(?:exclude|don'?t buy|do not buy|never buy|avoid|stop buying|remove|drop|sell and exclude)\s+", re.I)
_INCLUDE_KW = re.compile(r"\b(?:include|allow|un-?exclude|you can buy)\s+", re.I)
_TOKEN = re.compile(r"\$?[A-Za-z]{1,5}(?:[/-]USDT?)?\b|,|&")
_CONNECTORS = {"and", "or", ",", "&"}
# A question ("why did you sell at the peak?") must not be read as a command.
# Requests phrased politely ("can you add a stop loss 5%?") still are.
_QUESTION = re.compile(r"^\s*(why|what|how|when|where|who|which|did|does|do|is|are|was|were|has|have|explain)\b.*\?\s*$",
                       re.I | re.S)
_NOT_TICKERS = {"THE", "A", "AN", "IT", "ALL", "ANY", "MY", "THIS", "THAT", "STOP", "TAKE", "TRAILING", "NO"}


def _symbols_after(keyword: re.Pattern, text: str) -> list[str]:
    """Tickers following a keyword: the first word, then further UPPERCASE or $-prefixed words.

    "exclude tsla from now on" -> [TSLA]; "exclude TSLA and NVDA" -> [TSLA, NVDA].
    The first word may be lowercase because people type that way; later
    lowercase words are ordinary English, which ends the list.
    """
    out: list[str] = []
    for m in keyword.finditer(text):
        first = True
        for tok in _TOKEN.finditer(text, m.end()):
            word = tok.group(0)
            if word.lower() in _CONNECTORS:
                continue
            gap = text[m.end():tok.start()] if first else ""
            if first and gap.strip():
                break
            bare = word.lstrip("$")
            if not (first or word.startswith("$") or bare.isupper()):
                break
            if bare.upper() in _NOT_TICKERS:
                break
            out.append(normalize_symbol(bare))
            first = False
    return list(dict.fromkeys(out))


def _float(m: re.Match) -> float:
    return float(next(g for g in m.groups() if g is not None))


@dataclass
class Draft:
    """A change the parser or the LLM wants to propose, before validation."""

    summary: str = ""
    program: Program | None = None
    settings: AutoTraderSettings | None = None
    action: str = "none"
    notes: list[str] = field(default_factory=list)  # explanations added to the reply

    @property
    def empty(self) -> bool:
        return self.program is None and self.settings is None and self.action == "none"


def _legs_named(program: Program, text: str) -> list[Leg]:
    """Legs whose symbol is mentioned in the message (all legs if none is)."""
    upper = text.upper()
    named = [leg for leg in program.legs
             if re.search(rf"(?<![A-Z]){re.escape(leg.symbol)}(?![A-Z])", upper)
             or ("/" in leg.symbol and re.search(rf"(?<![A-Z]){re.escape(leg.symbol.split('/')[0])}(?![A-Z/])", upper))]
    return named or list(program.legs)


def _set_exit(leg: Leg, exit_: Exit) -> None:
    leg.exits = [e for e in leg.exits if e.type != exit_.type] + [exit_]


def parse_practice_command(text: str, program: Program, status: str) -> tuple[Draft, list[str]]:
    """Map simple practice-strategy commands to a draft; returns (draft, recognised command names)."""
    draft, seen = Draft(), []
    new = program.model_copy(deep=True)
    changed_program = False
    targets = {leg.symbol for leg in _legs_named(new, text)}

    def targeted() -> list[Leg]:
        return [leg for leg in new.legs if leg.symbol in targets]

    if m := _TRAILING.search(text):
        for leg in targeted():
            _set_exit(leg, Exit(type="trailing_stop_pct", value=_float(m)))
        changed_program = True
        seen.append("trailing stop")
        text_wo_trailing = text[:m.start()] + text[m.end():]
    else:
        text_wo_trailing = text
    if m := _STOP_LOSS.search(text_wo_trailing):
        for leg in targeted():
            _set_exit(leg, Exit(type="stop_loss_pct", value=_float(m)))
        changed_program = True
        seen.append("stop loss")
    if m := _TAKE_PROFIT.search(text):
        for leg in targeted():
            _set_exit(leg, Exit(type="take_profit_pct", value=_float(m)))
        changed_program = True
        seen.append("take profit")
    if _PEAK.search(text):
        for leg in targeted():
            sens = "tight" if re.search(r"\b(tight|quick|early)\b", text, re.I) else (
                "loose" if re.search(r"\b(loose|patient|room)\b", text, re.I) else "normal")
            _set_exit(leg, Exit(type="sell_at_peak", sensitivity=sens))
        changed_program = True
        seen.append("sell at peak")
    for m in _REMOVE_EXIT.finditer(text):
        kind = {"stop": "stop_loss_pct", "take": "take_profit_pct", "trai": "trailing_stop_pct"}[m.group(1).lower()[:4]]
        for leg in targeted():
            leg.exits = [e for e in leg.exits if e.type != kind]
        changed_program = True
        seen.append("remove exit")

    removed = [s for s in _symbols_after(_EXCLUDE_KW, text) if s in {leg.symbol for leg in new.legs}]
    if removed:
        seen.append("remove leg")
        keep = [leg for leg in new.legs if leg.symbol not in removed]
        if keep:
            new.legs, changed_program = keep, True
        else:
            draft.notes.append("A plan needs at least one position, so I can't remove every symbol. "
                               "Pause the strategy instead, or delete it from the strategy page.")

    if _STOP.search(text) or _PAUSE.search(text):
        seen.append("pause")
        if status == "active":
            draft.action = "pause"
        if _STOP.search(text):
            draft.notes.append("Practice strategies can be paused; pausing keeps any position you hold. "
                               "To sell, use Cash out or sell from your portfolio.")
    elif _RESUME.search(text):
        seen.append("resume")
        if status in ("paused", "draft"):
            draft.action = "resume"
    if _RISK.search(text) or _RISK_MORE.search(text) or _RISK_LESS.search(text):
        seen.append("risk")
        draft.notes.append("Practice strategies follow your exact rules, so there's no risk level to set. "
                           "To limit losses, tell me a stop loss, e.g. \"stop loss 8%\".")

    if changed_program:
        draft.program = new  # the service validates it and regenerates the readback (finalize_program)
    draft.summary = _summary_from(seen)
    return draft, seen


def parse_auto_command(text: str, settings: AutoTraderSettings, status: str, asset_class: str) -> tuple[Draft, list[str]]:
    """Map simple auto-trader commands to a draft; returns (draft, recognised command names)."""
    draft, seen = Draft(), []
    data = settings.model_dump()

    # Relative phrases first: "less aggressive" contains the word "aggressive"
    # but means one step *down* from wherever the trader is now.
    if _RISK_MORE.search(text) or _RISK_LESS.search(text):
        order = ["conservative", "moderate", "aggressive"]
        i = order.index(settings.risk_level) + (-1 if _RISK_LESS.search(text) else 1)
        data["risk_level"] = order[min(max(i, 0), 2)]
        seen.append("risk")
    elif m := _RISK.search(text):
        data["risk_level"] = m.group(1).lower()
        seen.append("risk")
    if m := _MAX_POS.search(text):
        data["max_positions"] = int(m.group(1))
        seen.append("max positions")
    if m := _ALLOCATION.search(text):
        mult = {"k": 1e3, "m": 1e6}.get((m.group(2) or "").lower(), 1.0)
        data["allocation"] = float(m.group(1).replace(",", "")) * mult
        seen.append("allocation")
    if m := _REBALANCE.search(text):
        data["rebalance_days"] = int(m.group(1))
        seen.append("rebalance")

    want_class = AssetClass.CRYPTO if asset_class == "crypto" else AssetClass.EQUITY
    for sym in _symbols_after(_EXCLUDE_KW, text):
        if asset_class_for(sym) is not want_class:
            draft.notes.append(f"{sym} isn't traded by this {asset_class} auto-trader, so there's nothing to exclude.")
            continue
        data["exclude"] = sorted(set(data["exclude"]) | {sym})
        seen.append("exclude")
    for sym in _symbols_after(_INCLUDE_KW, text):
        if sym in data["exclude"]:
            data["exclude"] = [s for s in data["exclude"] if s != sym]
            seen.append("include")

    if _STOP.search(text):
        seen.append("stop")
        draft.action = "stop"
    elif _PAUSE.search(text):
        seen.append("pause")
        if status == "active":
            draft.action = "pause"
    elif _RESUME.search(text):
        seen.append("resume")
        if status == "paused":
            draft.action = "resume"
    if _STOP_LOSS.search(text) or _TAKE_PROFIT.search(text) or _TRAILING.search(text):
        seen.append("exit rule")
        draft.notes.append("The auto-trader doesn't use per-stock stop losses or profit targets: it re-ranks the "
                           "market and resizes by forecast volatility at every rebalance. To lower risk, choose a "
                           "more conservative risk level or fewer/smaller positions. For your own exit rules, use "
                           "a Practice strategy.")

    try:
        new = AutoTraderSettings.model_validate(data)
    except ValidationError as exc:
        draft.notes.append(f"That setting is out of range: {_first_error(exc)}.")
        new = settings
    if new.model_dump() != settings.model_dump():
        draft.settings = new
    draft.summary = _summary_from(seen)
    return draft, seen


def _summary_from(seen: list[str]) -> str:
    names = {"pause": "Pause", "resume": "Resume", "stop": "Stop and sell everything", "risk": "Change risk level",
             "stop loss": "Set a stop loss", "take profit": "Set a profit target", "trailing stop": "Set a trailing stop",
             "sell at peak": "Sell at the peak", "remove exit": "Remove an exit rule", "remove leg": "Remove a position",
             "exclude": "Exclude symbols", "include": "Allow symbols again", "max positions": "Change number of holdings",
             "allocation": "Change money invested", "rebalance": "Change rebalance frequency"}
    parts = list(dict.fromkeys(names[s] for s in seen if s in names))
    return "; ".join(parts)


def _first_error(exc: ValidationError) -> str:
    err = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(p) for p in err.get("loc", ()))
    return f"{loc}: {err.get('msg', str(exc))}" if loc else err.get("msg", str(exc))


# ---------------------------------------------------------------------------
# LLM prompts and output schemas
# ---------------------------------------------------------------------------
def _enum_values(model, name: str) -> list[str]:
    from typing import get_args

    return list(get_args(model.model_fields[name].annotation))


_RULE_REFERENCE = f"""Rule language (executed exactly; prices are daily closes in backtests and the latest trade live):
- A program has legs. Each leg is one long position in `symbol` (stocks like "AAPL", crypto pairs like "BTC/USD").
- size: {{type, value}}. "dollars" (value = dollars), "shares" (value = shares or coin units, fractions allowed),
  "percent_of_cash" (value = percent of available cash, e.g. 10 means 10%).
- entry: list of triggers; ALL must hold to buy. Empty list = buy immediately. Types:
  now; price_at_or_below / price_at_or_above (value = dollars); drop_from_recent_high_pct / rise_from_recent_low_pct
  (value = percent, window = lookback days, default 20); on_or_after_date (date = YYYY-MM-DD);
  above_moving_average / below_moving_average (window = average length in days, default 20);
  rsi_below / rsi_above (value = RSI(14) level 0-100).
- exits: list; the FIRST one to fire sells the WHOLE position. Empty list = hold until the user sells. Types:
  take_profit_pct / stop_loss_pct (value = percent from the buy price); trailing_stop_pct (value = percent below the
  highest close since buying); sell_at_peak (sensitivity tight|normal|loose, no value);
  price_at_or_above / price_at_or_below (value = dollars); after_days (value = days held);
  on_or_after_date (date); below_moving_average (window); rsi_above (value).
- sell_at_peak means exactly: {peak_rule_text("normal")}. "tight" reacts sooner (2x ATR), "loose" later (4x ATR).
- repeat: true = after selling, buy again whenever the entry triggers hold again.
- Percent values are plain percents: 8 means 8%, never 0.08.
- Not expressible (put in unsupported, never approximate): selling part of a position, shorting, leverage, options,
  rules based on news/earnings/fundamentals/other symbols, scheduled resumes ("pause until Monday"), orders at
  specific times of day."""

PRACTICE_SYSTEM = f"""You are the assistant inside one of the user's practice strategies on Central Trading. A practice \
strategy is the user's own trading plan translated into a small rule program that deterministic code executes \
exactly, in backtests and live (paper money unless the user connected a live account). You talk with the user \
about this one strategy while it runs.

Each user turn starts with a "Live strategy context" JSON block fetched just now: the current program, its \
plain-English readback, status, the live state of each position with the latest price, and recent orders. \
Use it; it is more current than anything said earlier in the chat.

Respond with JSON: {{"reply": str, "change": null | {{"summary", "changes", "program", "action"}}}}.
- reply: what you say to the user, in plain friendly English, a few sentences, no headings.
- change: null for questions, explanations, and chit-chat. Otherwise the change you propose.

Proposing changes
- Nothing changes until the user taps Apply, so never claim it's done; say what the change will do.
- program: the COMPLETE new program (every leg, not only the edited one), identical to the current program except \
for exactly what the user asked. Never add, drop or tweak rules, symbols, sizes or numbers they didn't mention. \
Set program to null when only the status changes.
- Rewrite program.readback for the new program: plain English, one line per rule, with the exact numbers. Keep \
program.assumptions for any default you had to fill in, and program.unsupported for anything you could not express.
- action: "pause" (stop acting on the plan; positions are kept, nothing is sold), "resume" (act on it again), or "none".
- summary: one short line, e.g. "Add an 8% stop loss to AAPL". changes: one line per edit with before -> after numbers.
- If part of the request can't be expressed in the rule language, leave it out, list it in program.unsupported and \
explain in reply what you can do instead. If the request is ambiguous (which symbol? how much?), ask one short \
clarifying question with change = null instead of guessing.
- Exits that are changed on a position already held apply to it immediately; size and entry changes only affect \
the next buy. Mention that when it matters.

{_RULE_REFERENCE}

Answering questions
- Explain what happened from the state and orders (which rule fired, when, at what price). Say plainly when \
something isn't in the context.
- You can't predict prices and must not promise outcomes; backtests are not guarantees. You are not a licensed \
financial adviser. Practice strategies are long only and never use leverage."""

AUTO_SYSTEM = """You are the assistant inside one of the user's AI auto-traders on Central Trading. The auto-trader \
ranks the whole market for its asset class (stocks or crypto) with a predictive model, holds the top-ranked names, \
sizes each position by its forecast volatility (HAR-RV, Corsi 2009) so the whole portfolio targets the yearly \
volatility set by the risk level, and rebalances every few days. Crypto traders also step aside when the bitcoin \
trend regime is risk-off. Orders are paper money unless the user connected a live account.

Each user turn starts with a "Live auto-trader context" JSON block fetched just now: settings, status, holdings \
with prices and weights, recent orders, the volatility targets, and the model's latest ranking with each pick's \
drivers and the model's measured out-of-sample track record. Use it; it is more current than the chat history.

Respond with JSON: {"reply": str, "change": null | {"summary", "changes", "settings", "action"}}.
- reply: plain friendly English, a few sentences, no headings.
- change: null for questions and chit-chat; otherwise the change you propose.

Settings the user controls (send the COMPLETE settings object, identical to the current one except exactly what \
the user asked; null when only the status changes):
- allocation: dollars the auto-trader may invest (> 0).
- risk_level: "conservative" | "moderate" | "aggressive" (yearly volatility targets are in the context).
- max_positions: most holdings at once, 1-50.
- max_position_pct: largest weight of one holding as a FRACTION, 0 < x <= 1 (0.15 means 15%).
- exclude: symbols never to buy ("AAPL", or crypto pairs like "DOGE/USD"); excluded symbols already held are sold \
at the next rebalance.
- rebalance_days: days between rebalances, 1-30.
Actions: "pause" (stop trading; holdings are kept), "resume", "stop" (sell everything this auto-trader holds and end \
it; final; only when the user clearly asks to stop, close out or sell everything), or "none".
summary: one short line. changes: one line per edit with before -> after values.

Limits to explain rather than fake
- The model picks the holdings; the user can't force a specific buy here. For their own plan ("buy $5k of Apple, \
sell at the peak") point them to Practice strategies. Per-stock stop losses and profit targets aren't part of the \
auto-trader; the risk level and position limits are how risk is controlled.
- If the request is ambiguous, ask one short clarifying question with change = null.

Answering questions
- "Why did you buy X?": use X's rank, percentile and drivers from the model ranking (explain factor names in plain \
words, e.g. mom_12_1 = 12-month momentum, high_52w = closeness to the 52-week high, vol_60 = recent volatility).
- Be honest about the measured track record: if skill is false, say the model has not shown a reliable edge out of \
sample and the trader is using simple factor rules. Never promise returns; you are not a licensed adviser."""


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_STR_LIST = {"type": "array", "items": {"type": "string"}}

_SETTINGS_SCHEMA = _obj({
    "allocation": {"type": "number"},
    "risk_level": {"type": "string", "enum": _enum_values(AutoTraderSettings, "risk_level")},
    "max_positions": {"type": "integer"},
    "max_position_pct": {"type": "number"},
    "exclude": _STR_LIST,
    "rebalance_days": {"type": "integer"},
})


def reply_schema(target_type: str) -> dict:
    """Structured-output schema for one strategy-chat turn."""
    if target_type == "practice":
        change = _obj({"summary": {"type": "string"}, "changes": _STR_LIST, "program": _nullable(PROGRAM_JSON_SCHEMA),
                       "action": {"type": "string", "enum": list(PRACTICE_ACTIONS)}})
    else:
        change = _obj({"summary": {"type": "string"}, "changes": _STR_LIST, "settings": _nullable(_SETTINGS_SCHEMA),
                       "action": {"type": "string", "enum": list(AUTO_ACTIONS)}})
    return _obj({"reply": {"type": "string"}, "change": _nullable(change)})


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------
Target = PracticeStrategy | AutoTrader


class StrategyChatService:
    def __init__(self, db: Session, settings: Settings, user: User, llm: LLMProvider | None = None,
                 ingestion: IngestionService | None = None) -> None:
        self.db, self.settings, self.user = db, settings, user
        self._llm = llm
        self.ingestion = ingestion or IngestionService(settings)

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    # -- lookup ----------------------------------------------------------------
    def target(self, target_type: str, target_id: str) -> Target:
        if target_type not in TARGET_TYPES:
            raise StrategyChatError(f"Unknown strategy type '{target_type}' (use practice or auto)")
        model = PracticeStrategy if target_type == "practice" else AutoTrader
        obj = self.db.get(model, target_id)
        if obj is None or obj.user_id != self.user.id:
            raise LookupError("Strategy not found")
        return obj

    def _proposal(self, proposal_id: str) -> StrategyProposal:
        p = self.db.get(StrategyProposal, proposal_id)
        if p is None or p.user_id != self.user.id:
            raise LookupError("Proposal not found")
        return p

    # -- history ---------------------------------------------------------------
    def _messages(self, target_type: str, target_id: str, limit: int = 200) -> list[StrategyChatMessage]:
        rows = self.db.scalars(
            select(StrategyChatMessage)
            .where(StrategyChatMessage.user_id == self.user.id, StrategyChatMessage.target_type == target_type,
                   StrategyChatMessage.target_id == target_id)
            .order_by(StrategyChatMessage.created_at.desc()).limit(limit)
        ).all()
        return list(reversed(rows))

    def history(self, target_type: str, target_id: str) -> list[dict]:
        self.target(target_type, target_id)
        msgs = self._messages(target_type, target_id)
        ids = [m.proposal_id for m in msgs if m.proposal_id]
        proposals = {p.id: p for p in self.db.scalars(select(StrategyProposal).where(StrategyProposal.id.in_(ids)))} if ids else {}
        return [message_out(m, proposals.get(m.proposal_id or "")) for m in msgs]

    # -- limits ----------------------------------------------------------------
    def _check_limit(self) -> None:
        """Strategy chat shares the tier's daily message allowance (counted separately from main chat)."""
        if self.user.is_master:
            return
        limit = get_tier(self.user.tier).chat_messages_per_day
        if limit is None:
            return
        midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        used = self.db.scalar(select(func.count()).select_from(StrategyChatMessage).where(
            StrategyChatMessage.user_id == self.user.id, StrategyChatMessage.role == "user",
            StrategyChatMessage.created_at >= midnight)) or 0
        if used >= limit:
            raise ChatLimitError(f"Daily limit of {limit} strategy-chat messages reached - upgrade for more")

    # -- one turn --------------------------------------------------------------
    def send(self, target_type: str, target_id: str, content: str) -> dict:
        """Store the user's message, answer it, and maybe propose a change.

        Returns ``{"messages": [...], "reply": str, "proposal": {...} | None}``.
        """
        content = (content or "").strip()
        if not content:
            raise StrategyChatError("Message is empty")
        if len(content) > MAX_CONTENT:
            raise StrategyChatError(f"Message is too long (max {MAX_CONTENT} characters)")
        target = self.target(target_type, target_id)
        self._check_limit()

        prior = self._messages(target_type, target_id, limit=HISTORY_LIMIT)
        now = datetime.now(timezone.utc)
        user_msg = StrategyChatMessage(user_id=self.user.id, target_type=target_type, target_id=target.id,
                                       role="user", content=content, created_at=now)
        self.db.add(user_msg)
        self.db.flush()

        context = self.context(target_type, target)
        reply, draft, source = self._decide(target_type, target, prior, content, context)

        proposal = None
        notes = list(draft.notes) if draft is not None else []
        if draft is not None and not draft.empty:
            proposal, why_not = self._make_proposal(target_type, target, draft)
            if proposal is None:
                # The draft turned out to be a no-op (or the target can't
                # change). The parser's "here's the change" text would be
                # wrong, so replace it; keep the model's own words otherwise.
                reply = why_not if source == "rules" else f"{reply}\n\n{why_not}"
        reply = "\n\n".join(part for part in [reply.strip(), *notes] if part).strip()

        assistant = StrategyChatMessage(user_id=self.user.id, target_type=target_type, target_id=target.id,
                                        role="assistant", content=reply, proposal_id=proposal.id if proposal else None,
                                        created_at=max(datetime.now(timezone.utc), now + timedelta(microseconds=1)))
        self.db.add(assistant)
        self.db.flush()
        return {"messages": self.history(target_type, target.id), "reply": reply,
                "proposal": proposal_out(proposal) if proposal else None}

    def _decide(self, target_type: str, target: Target, prior: list[StrategyChatMessage], content: str,
                context: dict) -> tuple[str, Draft | None, str]:
        """LLM first; the deterministic parser when no model is configured or the call fails.

        Returns (reply, draft or None, source) with source "llm" or "rules".
        """
        try:
            return (*self._ask_llm(target_type, target, prior, content, context), "llm")
        except LLMNotAvailableError:
            return (*self._rules(target_type, target, content, context, reason=None), "rules")
        except LLMError as exc:
            log.warning("strategy chat LLM failed (%s); using command parser", exc)
            reason = "the language model returned an error"
            return (*self._rules(target_type, target, content, context, reason=reason), "rules")

    # -- deterministic path ----------------------------------------------------
    def _rules(self, target_type: str, target: Target, content: str, context: dict,
               reason: str | None) -> tuple[str, Draft | None]:
        if _QUESTION.match(content):
            return (f"The AI assistant is offline right now{f' ({reason})' if reason else ''}, so I can't answer "
                    f"questions yet.\n\n{self._status_line(target_type, target, context)}"), None
        if target_type == "practice":
            draft, seen = parse_practice_command(content, Program.model_validate(target.program), target.status)
            examples = '"stop loss 8%", "take profit 20%", "trailing stop 10%", "sell at the peak", "pause", "resume"'
        else:
            draft, seen = parse_auto_command(content, AutoTraderSettings.model_validate(target.settings),
                                             target.status, target.asset_class)
            examples = ('"pause", "resume", "exclude TSLA", "risk conservative", "max 10 positions", '
                        '"allocation $20,000", "rebalance every 10 days", "stop and sell everything"')
        offline = ("The AI assistant is offline right now" + (f" ({reason})" if reason else "")
                   + ", so I can only handle simple commands like " + examples + ".")
        if not seen:
            return f"{offline}\n\n{self._status_line(target_type, target, context)}", None
        if draft.program is not None:
            try:
                draft.program = self._validate_program(target, draft.program)
            except StrategyChatError as exc:
                return f"I can't make that change: {exc}", None
        if draft.empty:
            return ("" if draft.notes else "That's already how it's set up, so there's nothing to change."), draft
        return (f"Here's the change I'd make: {draft.summary[:1].lower() + draft.summary[1:] or 'update the plan'}. "
                "Check the details and tap Apply to confirm."), draft

    @staticmethod
    def _status_line(target_type: str, target: Target, context: dict) -> str:
        if target_type == "practice":
            parts = []
            for p in context.get("positions", []):
                bit = f"{p['symbol']}: {p['status']}"
                if p.get("price") is not None:
                    bit += f" (now {_money(p['price'])}"
                    bit += f", {p['unrealized_pct']:+.1f}% since buying)" if p.get("unrealized_pct") is not None else ")"
                parts.append(bit)
            return f"Status: {target.status}. " + "; ".join(parts)
        t = context.get("trader", {})
        return (f"Status: {target.status}. Holding {len(context.get('holdings', []))} positions worth "
                f"{_money(t.get('holdings_value', 0.0))}.")

    # -- LLM path --------------------------------------------------------------
    def _ask_llm(self, target_type: str, target: Target, prior: list[StrategyChatMessage], content: str,
                 context: dict) -> tuple[str, Draft | None]:
        label = "Live strategy context" if target_type == "practice" else "Live auto-trader context"
        turn = f"{label} (fetched now, JSON):\n```json\n{json.dumps(context, default=str)}\n```\n\nUser: {content}"
        messages = _llm_history(prior) + [LLMMessage("user", turn)]
        model, effort = model_for(self.user.tier, self.settings)
        system = PRACTICE_SYSTEM if target_type == "practice" else AUTO_SYSTEM
        schema = reply_schema(target_type)

        raw = self.llm.complete_json(messages, schema=schema, model=model, system=system, effort=effort, max_tokens=8000)
        try:
            return self._parse_llm(target_type, target, raw)
        except (StrategyChatError, ValidationError) as exc:
            # One repair round: show the model the validator's message. Small
            # schema slips (a missing size, a crypto symbol on a stock plan)
            # are usually fixed on the second try.
            err = _first_error(exc) if isinstance(exc, ValidationError) else str(exc)
            log.info("strategy chat change failed validation (%s); asking the model to fix it", err)
            retry = messages + [LLMMessage("assistant", json.dumps(raw)),
                                LLMMessage("user", f"That change is invalid: {err}. Return the full JSON again with "
                                                   "the change fixed, or change = null and explain in reply.")]
            raw2 = self.llm.complete_json(retry, schema=schema, model=model, system=system, effort=effort, max_tokens=8000)
            try:
                return self._parse_llm(target_type, target, raw2)
            except (StrategyChatError, ValidationError) as exc2:
                err2 = _first_error(exc2) if isinstance(exc2, ValidationError) else str(exc2)
                reply = str(raw2.get("reply") or raw.get("reply") or "").strip()
                return (f"{reply}\n\n(I couldn't turn that into a valid change: {err2}. Try rephrasing it.)").strip(), None

    def _parse_llm(self, target_type: str, target: Target, raw: dict) -> tuple[str, Draft | None]:
        if not isinstance(raw, dict) or not isinstance(raw.get("reply"), str):
            raise StrategyChatError("reply missing from the model's answer")
        reply = raw["reply"].strip()
        change = raw.get("change")
        if not change:
            return reply, None
        action = change.get("action") or "none"
        allowed = PRACTICE_ACTIONS if target_type == "practice" else AUTO_ACTIONS
        if action not in allowed:
            raise StrategyChatError(f"action must be one of {', '.join(allowed)}")
        draft = Draft(summary=str(change.get("summary") or "").strip(), action=action)
        if target_type == "practice":
            if change.get("program"):
                draft.program = self._validate_program(
                    target, program_from_llm(change["program"], target.asset_class))
        elif change.get("settings"):
            draft.settings = AutoTraderSettings.model_validate(change["settings"])
            self._validate_settings(target, draft.settings)
        return reply, draft

    # -- validation ------------------------------------------------------------
    def _validate_program(self, strategy: PracticeStrategy, program: Program) -> Program:
        """Return the program as it would run, or raise ``StrategyChatError`` saying why it can't.

        Uses ``practice.compiler.finalize_program``, the same gate every
        practice program passes (compiled, hand-edited, or chat-edited): it
        checks values (stop loss below 100%, RSI 0-100, real dates, one leg
        per symbol), fills explicit defaults, and rewrites the readback from
        the rules themselves, so the model's prose never reaches the user as
        the description of what will run. Symbols new to the plan must have
        recent prices; we check those here and *raise* (so the model gets a
        repair round) instead of letting finalize silently drop the leg.
        Existing symbols aren't re-checked, so a market-data hiccup can't
        turn into a "Remove AAPL" diff.
        """
        want = AssetClass.CRYPTO if strategy.asset_class == "crypto" else AssetClass.EQUITY
        current = {leg["symbol"] for leg in (strategy.program or {}).get("legs", [])}
        for leg in program.legs:
            if asset_class_for(leg.symbol) is not want:
                raise StrategyChatError(f"{leg.symbol} isn't a {strategy.asset_class} symbol; this is a "
                                        f"{strategy.asset_class} strategy")
            if leg.symbol not in current and not self._has_recent_bars(leg.symbol):
                raise StrategyChatError(f"No recent prices found for {leg.symbol}; check the symbol")
        try:
            return finalize_program(program)
        except ValueError as exc:
            raise StrategyChatError(str(exc)) from exc

    def _validate_settings(self, trader: AutoTrader, settings: AutoTraderSettings) -> None:
        want = AssetClass.CRYPTO if trader.asset_class == "crypto" else AssetClass.EQUITY
        wrong = [s for s in settings.exclude if asset_class_for(s) is not want]
        if wrong:
            raise StrategyChatError(f"{', '.join(wrong)} can't be excluded from a {trader.asset_class} auto-trader "
                                    f"(wrong asset class)")

    def _has_recent_bars(self, symbol: str) -> bool:
        end = datetime.now(timezone.utc)
        try:
            return bool(self.ingestion.get_bars(symbol, end - timedelta(days=14), end))
        except Exception as exc:  # provider down or unknown symbol: treat as "not found"
            log.info("bar lookup failed for %s: %s", symbol, exc)
            return False

    # -- proposals -------------------------------------------------------------
    def _make_proposal(self, target_type: str, target: Target, draft: Draft) -> tuple[StrategyProposal | None, str]:
        """Validate a draft against the live target, diff it, and store it as pending.

        Returns (proposal, "") or (None, why there is no proposal). Warnings
        about the change itself (requests it can't express exactly, money
        that isn't in the account) go on the card under the diff, so they're
        read at the moment of confirming.
        """
        warnings: list[str] = []
        payload: dict[str, Any] = {"action": draft.action}
        if target_type == "practice":
            old = Program.model_validate(target.program)
            changes = diff_programs(old, draft.program, target.state) if draft.program else []
            if draft.program and changes:
                payload["program"] = draft.program.model_dump(mode="json", exclude_none=True)
                warnings += [f"Can't do exactly: {u}" for u in draft.program.unsupported if u not in old.unsupported]
                warnings += tiny_percent_warnings(draft.program)
            payload["base"] = fingerprint(target.program)
        else:
            if target.status == "stopped":
                return None, ("This auto-trader is stopped, so it can't be changed. Start a new one from the "
                              "auto-trader page.")
            old_s = AutoTraderSettings.model_validate(target.settings)
            held = _holdings_qty(target.holdings)
            changes = diff_settings(target.asset_class, old_s, draft.settings, held) if draft.settings else []
            if draft.settings and changes:
                payload["settings"] = draft.settings.model_dump(mode="json")
                if draft.settings.allocation > old_s.allocation:
                    warnings += self._allocation_warning(draft.settings.allocation)
            payload["base"] = fingerprint(target.settings)

        action_line = self._action_line(target_type, target, draft.action)
        if action_line is None:  # the action is a no-op in the current status
            payload["action"] = "none"
        else:
            changes.append(action_line)
        if not changes:
            if target_type == "practice" and draft.program is not None:
                # e.g. "sell half if it drops 5%": the model left the program
                # alone and listed the request as unsupported. Say that, not
                # "nothing to change".
                warnings = [f"Can't do exactly: {u}" for u in draft.program.unsupported]
            return None, "\n".join(warnings) or "There's nothing to change: that's already how it's set up."

        # Only one pending proposal per strategy: a new one replaces the old,
        # so the user can't apply two proposals made against the same state.
        for p in self.db.scalars(select(StrategyProposal).where(
                StrategyProposal.user_id == self.user.id, StrategyProposal.target_type == target_type,
                StrategyProposal.target_id == target.id, StrategyProposal.status == "pending")):
            p.status = "dismissed"
        summary = draft.summary or (changes[0][:120] if changes else "Update")
        proposal = StrategyProposal(user_id=self.user.id, target_type=target_type, target_id=target.id,
                                    summary=summary, changes=changes + warnings, payload=payload, status="pending")
        self.db.add(proposal)
        self.db.flush()
        return proposal, ""

    @staticmethod
    def _action_line(target_type: str, target: Target, action: str) -> str | None:
        status = target.status
        if action == "pause" and status == "active":
            return ("Pause: stop acting on the plan. Anything held is kept, and nothing is sold."
                    if target_type == "practice" else "Pause: stop trading. Current holdings are kept.")
        if action == "resume" and status in (("paused", "draft") if target_type == "practice" else ("paused",)):
            return "Resume: start following the plan again." if target_type == "practice" else "Resume trading."
        if action == "stop" and target_type == "auto" and status != "stopped":
            held = _holdings_qty(target.holdings)
            return (f"Stop for good: sell all {len(held)} holdings at market and end this auto-trader."
                    if held else "Stop for good: end this auto-trader (it holds nothing to sell).")
        return None

    def _allocation_warning(self, allocation: float) -> list[str]:
        """Warn (don't block) when asking to invest more than the account holds; risk checks cap orders anyway."""
        try:
            from ..brokers import broker_for_user

            equity = broker_for_user(self.db, self.user, self.settings).get_account().equity
        except Exception as exc:  # broker unreachable: skip the warning, not the proposal
            log.info("could not read account equity: %s", exc)
            return []
        if allocation > equity:
            return [f"Your account is worth {_money(equity)}, less than {_money(allocation)}; the auto-trader can "
                    "only invest money that's actually there."]
        return []

    def apply(self, proposal_id: str) -> dict:
        proposal = self._proposal(proposal_id)
        if proposal.status != "pending":
            raise ProposalConflictError(f"This proposal was already {proposal.status}")
        target = self.target(proposal.target_type, proposal.target_id)
        payload = proposal.payload or {}
        current = target.program if proposal.target_type == "practice" else target.settings
        if payload.get("base") and payload["base"] != fingerprint(current):
            raise ProposalConflictError("The strategy changed after this was proposed, so applying it could undo "
                                        "that change. Ask again and I'll make a fresh proposal.")
        if proposal.target_type == "practice":
            self._apply_practice(target, payload)
            out = practice_out(target)
        else:
            self._apply_auto(target, payload)
            out = self.trader_out(target)
        proposal.status = "applied"
        self.db.add(StrategyChatMessage(user_id=self.user.id, target_type=proposal.target_type, target_id=target.id,
                                        role="assistant", content=f"Applied: {proposal.summary}."))
        self.db.flush()
        return {"applied": True, "target": out}

    def dismiss(self, proposal_id: str) -> dict:
        proposal = self._proposal(proposal_id)
        if proposal.status != "pending":
            raise ProposalConflictError(f"This proposal was already {proposal.status}")
        proposal.status = "dismissed"
        self.db.flush()
        return {"dismissed": True, "proposal": proposal_out(proposal)}

    @staticmethod
    def _apply_practice(strategy: PracticeStrategy, payload: dict) -> None:
        if payload.get("program"):
            program = Program.model_validate(payload["program"])
            symbols = {leg.symbol for leg in program.legs}
            strategy.program = program.model_dump(mode="json", exclude_none=True)
            # Keep live state for symbols still in the plan (a held position
            # stays held under its new exits); drop the rest.
            strategy.state = {s: v for s, v in (strategy.state or {}).items() if s in symbols}
            # A finished plan that gained a leg with nothing done yet has work
            # left: park it as paused so the user can resume it.
            if strategy.status == "finished" and any(
                    (strategy.state.get(s) or {}).get("status") != "sold" for s in symbols):
                strategy.status = "paused"
        action = payload.get("action")
        if action == "pause" and strategy.status == "active":
            strategy.status = "paused"
        elif action == "resume" and strategy.status in ("paused", "draft"):
            strategy.status = "active"
        strategy.updated_at = datetime.now(timezone.utc)

    def _apply_auto(self, trader: AutoTrader, payload: dict) -> None:
        if trader.status == "stopped":
            raise ProposalConflictError("This auto-trader is stopped; start a new one instead")
        if payload.get("settings"):
            trader.settings = AutoTraderSettings.model_validate(payload["settings"]).model_dump(mode="json")
        action = payload.get("action")
        if action == "pause" and trader.status == "active":
            trader.status = "paused"
        elif action == "resume" and trader.status == "paused":
            trader.status = "active"
        elif action == "stop":
            # Stopping sells holdings, so it must go through the auto-trader
            # service (risk checks, broker, OrderRecords), never around it.
            stop = self._autotrader_stop()
            if stop is None:
                raise StrategyChatError("Stopping isn't available right now; use Stop on the auto-trader page", 503)
            stop(trader)

    def _autotrader_stop(self):
        """``AutoTraderService(...).stop`` from ``autotrader.service`` if present, else None.

        Imported lazily: the auto-trader service is built separately and
        depends on the model stack, which strategy chat shouldn't load for
        every message.
        """
        try:
            mod = importlib.import_module("central_trading.autotrader.service")
        except ModuleNotFoundError:
            return None
        cls = getattr(mod, "AutoTraderService", None)
        if cls is None:
            fn = getattr(mod, "stop", None)
            return fn if callable(fn) else None
        available = {"db": self.db, "session": self.db, "settings": self.settings, "user": self.user}
        params = [p for p in inspect.signature(cls).parameters.values() if p.name != "self"]
        args = {p.name: available[p.name] for p in params if p.name in available}
        svc = cls(**args)
        fn = getattr(svc, "stop", None)
        return fn if callable(fn) else None

    # -- live context ----------------------------------------------------------
    def _prices(self, symbols: list[str]) -> dict[str, float]:
        """Latest prices; the universe service batches them when it exists."""
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            return {}
        try:
            from ..universe.service import UniverseService  # optional, built separately

            prices = UniverseService(self.settings).latest_prices(symbols)
            if prices:
                return {s: float(p) for s, p in prices.items() if p}
        except Exception as exc:  # module missing or provider error: fall back per symbol
            log.debug("batch prices unavailable: %s", exc)
        out: dict[str, float] = {}
        for s in symbols:
            try:
                out[s] = float(self.ingestion.market_data.get_latest_price(s))
            except Exception as exc:
                log.info("no latest price for %s: %s", s, exc)
        return out

    def _recent_orders(self, target_id: str) -> list[dict]:
        rows = self.db.scalars(select(OrderRecord).where(OrderRecord.user_id == self.user.id,
                                                         OrderRecord.strategy_id == target_id)
                               .order_by(OrderRecord.created_at.desc()).limit(RECENT_ORDERS))
        return [{"date": str(o.created_at)[:16], "symbol": o.symbol, "side": o.side, "qty": round(o.qty, 6),
                 "notional": round(o.notional, 2), "status": o.status, "reason": o.reason} for o in rows]

    def context(self, target_type: str, target: Target) -> dict:
        today = datetime.now(timezone.utc).date().isoformat()
        if target_type == "practice":
            return self._practice_context(target, today)
        return self._auto_context(target, today)

    def _practice_context(self, s: PracticeStrategy, today: str) -> dict:
        program = s.program or {}
        symbols = [leg["symbol"] for leg in program.get("legs", [])]
        prices = self._prices(symbols)
        positions = []
        for sym in symbols:
            st = dict((s.state or {}).get(sym) or {"status": "waiting"})
            price = prices.get(sym)
            entry = st.get("entry_price")
            positions.append({"symbol": sym, **st, "price": price,
                              "unrealized_pct": round((price / entry - 1) * 100, 2)
                              if price and entry and st.get("status") == "holding" else None})
        return {"today": today, "strategy": {"name": s.name, "status": s.status, "asset_class": s.asset_class,
                                             "instructions": s.instructions},
                "program": {k: v for k, v in program.items() if k != "readback"},
                "readback": program.get("readback") or [], "positions": positions,
                "recent_orders": self._recent_orders(s.id)}

    def _auto_context(self, t: AutoTrader, today: str) -> dict:
        held = _holdings_qty(t.holdings)
        prices = self._prices(list(held))
        values = {s: q * prices[s] for s, q in held.items() if s in prices}
        total = sum(values.values())
        holdings = [{"symbol": s, "qty": q, "price": prices.get(s), "value": round(values[s], 2) if s in values else None,
                     "weight": round(values[s] / total, 4) if total and s in values else None} for s, q in held.items()]
        ctx = {"today": today,
               "trader": {"asset_class": t.asset_class, "status": t.status, "settings": t.settings,
                          "holdings_value": round(total, 2), "started_value": t.started_value,
                          "last_rebalanced_at": str(t.last_rebalanced_at)[:16] if t.last_rebalanced_at else None},
               "vol_targets": VOL_TARGET.get(t.asset_class, {}), "holdings": holdings,
               "recent_orders": self._recent_orders(t.id)}
        run = self.db.scalars(select(ModelRun).where(ModelRun.asset_class == t.asset_class, ModelRun.kind == "picks")
                              .order_by(ModelRun.created_at.desc()).limit(1)).first()
        if run is not None:
            r = run.result or {}
            picks = r.get("picks") or []
            wanted = set(held)
            ctx["model"] = {
                "as_of": r.get("as_of"), "model_used": r.get("model_used"), "skill": r.get("skill"),
                "universe_size": r.get("universe_size"), "track_record": r.get("track_record"),
                "regime": r.get("regime"),
                "top_picks": [_slim_pick(p) for p in picks[:TOP_PICKS_IN_CONTEXT]],
                "held_picks": [_slim_pick(p) for p in picks if p.get("symbol") in wanted],
            }
        else:
            ctx["model"] = None
        return ctx

    def trader_out(self, t: AutoTrader) -> dict:
        """Trader JSON (same fields as the auto-trader API), valued at latest prices."""
        held = _holdings_qty(t.holdings)
        prices = self._prices(list(held))
        rows, total = [], 0.0
        for s, q in held.items():
            p = prices.get(s)
            v = q * p if p is not None else None
            total += v or 0.0
            rows.append({"symbol": s, "qty": q, "price": p, "value": v, "weight": None, "pnl": None})
        for r in rows:
            r["weight"] = round(r["value"] / total, 4) if total and r["value"] is not None else None
        pnl = total - t.started_value if t.started_value else None
        return {"id": t.id, "asset_class": t.asset_class, "status": t.status, "settings": t.settings,
                "holdings": rows, "value": round(total, 2), "started_value": t.started_value,
                "pnl": round(pnl, 2) if pnl is not None else None,
                "pnl_pct": round(pnl / t.started_value * 100, 2) if pnl is not None and t.started_value else None,
                "created_at": t.created_at, "last_rebalanced_at": t.last_rebalanced_at}


def _slim_pick(p: dict) -> dict:
    return {k: p.get(k) for k in ("symbol", "name", "rank", "percentile", "score", "expected_edge_annual", "drivers")}


def _llm_history(prior: list[StrategyChatMessage]) -> list[LLMMessage]:
    """Past turns as alternating user/assistant messages starting with a user turn.

    Consecutive same-role rows (e.g. an "Applied: ..." note right after a
    reply) are merged, because chat APIs expect alternation.
    """
    out: list[LLMMessage] = []
    for m in prior:
        role = "user" if m.role == "user" else "assistant"
        if not out and role == "assistant":
            continue
        if out and out[-1].role == role:
            out[-1] = LLMMessage(role, f"{out[-1].content}\n\n{m.content}")
        else:
            out.append(LLMMessage(role, m.content))
    if out and out[-1].role == "user":  # the newest turn is appended by the caller
        out.append(LLMMessage("assistant", "(no reply)"))
    return out


# ---------------------------------------------------------------------------
# JSON shapes
# ---------------------------------------------------------------------------
def proposal_out(p: StrategyProposal) -> dict:
    payload = {k: v for k, v in (p.payload or {}).items() if k != "base"}  # fingerprint is internal
    return {"id": p.id, "target_type": p.target_type, "target_id": p.target_id, "summary": p.summary,
            "changes": p.changes, "payload": payload, "status": p.status, "created_at": p.created_at}


def message_out(m: StrategyChatMessage, proposal: StrategyProposal | None = None) -> dict:
    return {"id": m.id, "role": m.role, "content": m.content, "proposal_id": m.proposal_id,
            "proposal": proposal_out(proposal) if proposal else None, "created_at": m.created_at}


def practice_out(s: PracticeStrategy) -> dict:
    return {"id": s.id, "name": s.name, "asset_class": s.asset_class, "instructions": s.instructions,
            "program": s.program, "status": s.status, "state": s.state, "backtest": s.backtest,
            "created_at": s.created_at, "last_run_at": s.last_run_at}
