"""Plain-English trading instructions -> an exact, validated practice ``Program``.

    "Put $5k in Apple, hold it, and sell when it peaks and starts to drop"
        --LLM (or keyword reader)--> Program(legs=[Leg(AAPL, $5,000, exits=[sell_at_peak])])
        --code--> validated, defaults filled, symbols checked, readback written

Design choices, and why:

* **The LLM only translates.** It maps phrases onto the small rule language
  in ``program.py`` under a structured-output schema. It is told never to
  invent rules: anything the language can't express exactly goes into
  ``unsupported`` so the user sees it was *not* done, rather than getting
  a silent approximation.
* **The readback is written by code, from the final program.** The user
  approves the readback before anything runs, so it must describe exactly
  what will execute. If we showed the model's own prose, a model mistake
  could make the text and the rules disagree. ``render_readback`` turns
  each rule into one sentence with its exact numbers, and uses
  ``peak_rule_text`` for ``sell_at_peak`` so that rule's definition is
  spelled out.
* **Defaults are explicit.** Where a rule needs a value the user didn't
  give (a 20-day window, RSI period 14, "normal" peak sensitivity), we
  write it into the program and add a line to ``assumptions``.
* **One repair round.** If the model's JSON doesn't validate, it gets the
  validation errors back once. Structured-output models usually fix such
  slips when told precisely what failed.
* **Offline fallback.** With no LLM configured (tests, demos) a keyword
  reader handles simple plans ("buy $X of SYM", "N shares", "sell if it
  drops N%", "take profit at N%", "trailing stop N%", "sell at the peak",
  "hold"), and says plainly that it is the simple reader.
* **Symbols must exist.** Each leg's symbol must have recent daily bars
  from our market data. A typo like "APPL" is reported, not traded.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from pydantic import ValidationError

from ..config import Settings
from ..ingestion.types import KNOWN_CRYPTO, normalize_symbol
from ..llm import LLMError, LLMMessage, get_llm
from .program import PEAK_ATR_MULTIPLE, Exit, Leg, Program, Size, Trigger, peak_rule_text
from .program_schema import PROGRAM_JSON_SCHEMA, program_from_llm
from .simulator import DEFAULT_WINDOW, RSI_PERIOD, BarSource

log = logging.getLogger(__name__)

DEFAULT_DOLLARS = 1_000.0  # keyword reader only, when the user names no amount (stated as an assumption)
_STOCK_SYMBOL = re.compile(r"[A-Z]{1,5}(\.[A-Z])?")
_CRYPTO_SYMBOL = re.compile(r"[A-Z0-9]{2,10}/(USD|USDT|USDC)")

# Types that need a numeric ``value`` / a ``date``.
_VALUE_TRIGGERS = {"price_at_or_below", "price_at_or_above", "drop_from_recent_high_pct", "rise_from_recent_low_pct",
                   "rsi_below", "rsi_above"}
_VALUE_EXITS = {"take_profit_pct", "stop_loss_pct", "trailing_stop_pct", "price_at_or_above", "price_at_or_below",
                "after_days", "rsi_above"}
_WINDOW_TYPES = {"drop_from_recent_high_pct", "rise_from_recent_low_pct", "above_moving_average",
                 "below_moving_average", "rsi_below", "rsi_above"}


@dataclass(frozen=True)
class CompileResult:
    program: Program
    compiler: str  # "llm" | "rules"


# ---------------------------------------------------------------------------
# LLM prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You translate a user's own trading plan into Central Trading's practice rule language. \
Deterministic code executes your output exactly, in backtests and with real orders, so precision matters more \
than anything else. You are a translator, not an advisor: do exactly what the user said, nothing more.

THE LANGUAGE
A program is a list of legs. A leg is ONE position in ONE symbol:
- symbol: a US stock/ETF ticker (AAPL, SPY, BRK.B) for asset class "stocks", or a crypto pair BASE/USD \
(BTC/USD, ETH/USD) for "crypto". Convert company/coin names to tickers (Apple -> AAPL, Alphabet/Google -> GOOGL, \
Meta/Facebook -> META, Berkshire -> BRK.B, bitcoin -> BTC/USD, ether/ethereum -> ETH/USD).
- size: {{"type": "dollars", "value": 5000}} for "$5k"; {{"type": "shares", "value": 10}} for "10 shares" \
(or "0.5 bitcoin" = 0.5 units); {{"type": "percent_of_cash", "value": 20}} for "20% of my cash/account".
- entry: buy when ALL entry triggers are true. Empty list = buy immediately. Trigger types:
  now; price_at_or_below (value=$ price, "buy when it dips to $150"); price_at_or_above (value=$ price, \
"buy if it breaks above $200"); drop_from_recent_high_pct (value=%, window=days, "buy after a 10% pullback"); \
rise_from_recent_low_pct (value=%, window=days); on_or_after_date (date=YYYY-MM-DD); above_moving_average / \
below_moving_average (window=days of a SIMPLE moving average); rsi_below / rsi_above (value=RSI level, window=RSI period).
- exits: sell the WHOLE position when ANY exit fires. Empty list = hold until the user sells ("keep it", "hold it"). \
Exit types:
  take_profit_pct (value=% gain from the buy price, "sell when it's up 25%"); stop_loss_pct (value=% loss from the \
buy price, "sell if it drops 8%", "stop loss at 8%"); trailing_stop_pct (value=% fall from the highest price since \
buying, "sell if it falls 10% from its high", "trailing stop 10%"); sell_at_peak (sensitivity tight|normal|loose; \
"sell when it peaks", "sell at the top", "sell before it drops", "sell when it's about to drop / starts turning down"); \
price_at_or_above (value=$, "sell when it hits $250"); price_at_or_below (value=$, "sell if it falls below $90"); \
after_days (value=calendar days, "hold for 3 months" = 90, weeks = 7 days, months = 30 days, years = 365 days); \
on_or_after_date (date=YYYY-MM-DD); below_moving_average (window=days); rsi_above (value=RSI level, window=RSI period).
- repeat: true ONLY if the user says to do it again / every time / keep trading it in and out. Otherwise false.

sell_at_peak is defined mechanically ({peak_rule_text("normal")}). Use sensitivity "tight" if the user wants to \
protect gains quickly/sell early (k={PEAK_ATR_MULTIPLE["tight"]:g}), "loose" if they want to give it room or let it \
run (k={PEAK_ATR_MULTIPLE["loose"]:g}), otherwise "normal" (k={PEAK_ATR_MULTIPLE["normal"]:g}).

RULES
1. Percentages are whole numbers: 10 means 10%. Prices are dollars per share/coin. Dates are ISO YYYY-MM-DD; \
resolve relative dates ("next Friday", "end of the year") against today's date given below.
2. Never invent a rule, amount, symbol or condition the user did not ask for. Do not add a stop loss "for safety". \
If the user gave no amount, use dollars 1000 and say so in assumptions.
3. Anything that can't be expressed EXACTLY goes in `unsupported` as a short sentence saying what was not done and \
why, e.g.: short selling, options, leverage/margin; selling only part of a position; buying more of a symbol you \
already hold (one leg per symbol); OR-conditions for entry; news, earnings or fundamentals triggers; recurring \
deposits / dollar-cost averaging; assets of the other asset class (stocks vs crypto, they live on separate pages); \
themes without named assets ("some AI stocks") - ask them to name the stocks. Leave such parts out of the legs.
4. `assumptions` lists every default or interpretation you chose (e.g. "'sell if it drops 10%' is measured from \
your buy price", "3 months = 90 days").
5. `readback`: one plain-English line per rule with the exact numbers. Code regenerates it from your rules, \
but write it anyway: it is how you check your own work.
6. Use null for fields a rule doesn't use. Keep legs in the order the user mentioned them."""


def _user_message(text: str, asset_class: str, today: date) -> str:
    page = ("US stocks and ETFs only (no crypto)" if asset_class == "stocks"
            else "crypto pairs quoted in USD only (no stocks)")
    return (f"Asset class: {asset_class} - this page trades {page}.\nToday's date: {today.isoformat()}\n"
            f"The user's plan:\n\"\"\"\n{text.strip()}\n\"\"\"")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compile_instructions(text: str, asset_class: str, settings: Settings, ingestion: BarSource | None = None,
                         today: date | None = None) -> Program:
    """Translate ``text`` into a finalized ``Program`` (see module docstring)."""
    return compile_detailed(text, asset_class, settings, ingestion, today).program


def compile_detailed(text: str, asset_class: str, settings: Settings, ingestion: BarSource | None = None,
                     today: date | None = None) -> CompileResult:
    if asset_class not in ("stocks", "crypto"):
        raise ValueError("asset_class must be 'stocks' or 'crypto'")
    text = (text or "").strip()
    if len(text) < 3:
        raise ValueError("Describe your plan in a sentence or two")
    today = today or datetime.now(timezone.utc).date()
    program: Program | None = None
    compiler = "llm"
    try:
        program = _compile_with_llm(text, asset_class, settings, today)
    except LLMError as exc:
        log.info("LLM unavailable for practice compile (%s); using the keyword reader", exc)
    except ValueError as exc:  # the model's output failed validation twice
        log.warning("LLM practice compile produced an invalid program (%s); using the keyword reader", exc)
    if program is None:
        compiler = "rules"
        program = compile_with_rules(text, asset_class)
    return CompileResult(finalize_program(program, ingestion=ingestion), compiler)


def _compile_with_llm(text: str, asset_class: str, settings: Settings, today: date) -> Program:
    llm = get_llm()
    messages = [LLMMessage("user", _user_message(text, asset_class, today))]
    last_error = ""
    for _attempt in range(2):
        raw = llm.complete_json(messages, schema=PROGRAM_JSON_SCHEMA, model=settings.llm_model_utility,
                                system=SYSTEM_PROMPT, effort=settings.llm_effort_utility, max_tokens=6000)
        try:
            program = program_from_llm(raw, asset_class)
            errors = validate_program(program)
        except ValidationError as exc:
            errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        if not errors:
            return program
        last_error = "; ".join(errors)
        messages += [LLMMessage("assistant", json.dumps(raw)),
                     LLMMessage("user", "That program failed validation: " + last_error
                                + ". Return the corrected program. Move anything that can't be expressed into "
                                  "`unsupported` instead of guessing.")]
    raise ValueError(last_error)


def validate_program(program: Program) -> list[str]:
    """Checks the pydantic types can't express. Returns readable problems (empty = valid)."""
    errors: list[str] = []
    seen: set[str] = set()
    for leg in program.legs:
        s = leg.symbol
        pattern = _CRYPTO_SYMBOL if program.asset_class == "crypto" else _STOCK_SYMBOL
        if not pattern.fullmatch(s):
            other = "a crypto pair like BTC/USD" if program.asset_class == "crypto" else "a stock ticker like AAPL"
            errors.append(f"{s}: not {other}")
        if s in seen:
            errors.append(f"{s}: appears in more than one leg (one position per symbol; put the extra buy in unsupported)")
        seen.add(s)
        if leg.size.type == "percent_of_cash" and leg.size.value > 100:
            errors.append(f"{s}: can't use more than 100% of cash")
        for t in leg.entry:
            errors += _rule_errors(s, "entry", t, t.type in _VALUE_TRIGGERS)
        for e in leg.exits:
            errors += _rule_errors(s, "exit", e, e.type in _VALUE_EXITS)
            if e.type in ("stop_loss_pct", "trailing_stop_pct") and e.value is not None and not 0 < e.value < 100:
                errors.append(f"{s}: {e.type} must be between 0 and 100 percent")
    return errors


def _rule_errors(symbol: str, kind: str, rule: Trigger | Exit, needs_value: bool) -> list[str]:
    out = []
    name = f"{symbol} {kind} {rule.type}"
    if needs_value and (rule.value is None or rule.value <= 0):
        out.append(f"{name}: needs a positive value")
    if rule.type in ("rsi_below", "rsi_above") and rule.value is not None and not 0 < rule.value < 100:
        out.append(f"{name}: RSI levels are between 0 and 100")
    if rule.type in ("drop_from_recent_high_pct",) and rule.value is not None and rule.value >= 100:
        out.append(f"{name}: a drop must be under 100%")
    if rule.type == "on_or_after_date":
        try:
            date.fromisoformat((rule.date or "")[:10])
        except ValueError:
            out.append(f"{name}: needs a date as YYYY-MM-DD")
    if rule.window is not None and not 2 <= rule.window <= 400:
        out.append(f"{name}: window must be 2-400 days")
    return out


def finalize_program(program: Program, *, ingestion: BarSource | None = None,
                     extra_assumptions: list[str] | tuple[str, ...] = ()) -> Program:
    """Validate, fill explicit defaults, drop unknown symbols, and regenerate the readback.

    Used after compiling, when a user edits a program by hand
    (``PUT /practice/{id}/program``) and by strategy chat before it proposes
    a new program, so every program that can run went through the same checks.
    Raises ``ValueError`` with readable problems if it can't run.
    """
    errors = validate_program(program)
    if errors:
        raise ValueError("This plan can't run as written: " + "; ".join(errors))
    p = program.model_copy(deep=True)
    assumptions = list(p.assumptions) + list(extra_assumptions)
    unsupported = list(p.unsupported)

    for leg in p.legs:
        for rule in [*leg.entry, *leg.exits]:
            if rule.type in _WINDOW_TYPES and rule.window is None:
                if rule.type in ("rsi_below", "rsi_above"):
                    rule.window = RSI_PERIOD
                    assumptions.append(f"{leg.symbol}: RSI uses the standard {RSI_PERIOD}-day period.")
                else:
                    rule.window = DEFAULT_WINDOW
                    what = "average" if "moving_average" in rule.type else "lookback"
                    assumptions.append(f"{leg.symbol}: used a {DEFAULT_WINDOW}-day {what} (no length was given).")
            if isinstance(rule, Exit) and rule.type == "sell_at_peak" and rule.sensitivity is None:
                rule.sensitivity = "normal"
                assumptions.append(f"{leg.symbol}: 'sell at the peak' uses normal sensitivity.")
        if leg.repeat and (not leg.entry or all(t.type == "now" for t in leg.entry)):
            assumptions.append(f"{leg.symbol}: repeats with no buy condition, so it buys again the day after each sale.")

    if ingestion is not None:
        missing = missing_symbols(p, ingestion)
        if missing:
            unsupported += [f"No market data found for {s}; check the ticker." for s in missing]
            p.legs = [leg for leg in p.legs if leg.symbol not in missing]
            if not p.legs:
                raise ValueError(f"Couldn't find market data for {', '.join(missing)}. Check the symbol and try again.")

    p.assumptions = list(dict.fromkeys(a.strip() for a in assumptions if a and a.strip()))
    p.unsupported = list(dict.fromkeys(u.strip() for u in unsupported if u and u.strip()))
    p.readback = render_readback(p)
    return p


def missing_symbols(program: Program, ingestion: BarSource) -> list[str]:
    """Symbols with no daily bars in the last two weeks (covers weekends and holidays)."""
    end = datetime.now(timezone.utc)
    out = []
    for leg in program.legs:
        try:
            bars = ingestion.get_bars(leg.symbol, end - timedelta(days=14), end, "1Day")
        except Exception as exc:  # unknown symbols make some providers return 4xx
            log.info("no bars for %s: %s", leg.symbol, exc)
            bars = []
        if not bars:
            out.append(leg.symbol)
    return out


# ---------------------------------------------------------------------------
# Readback: one sentence per rule, generated from the program itself
# ---------------------------------------------------------------------------

def _money(x: float) -> str:
    return f"${x:,.0f}" if float(x).is_integer() else f"${x:,.2f}"


def _price(x: float) -> str:
    return f"${x:,.2f}"


def _num(x: float) -> str:
    return f"{x:g}"


def _size_text(leg: Leg, asset_class: str) -> str:
    v = leg.size.value
    match leg.size.type:
        case "dollars":
            return f"{_money(v)} of {leg.symbol}"
        case "shares":
            if asset_class == "crypto":
                return f"{_num(v)} {leg.symbol.split('/')[0]}"
            return f"{_num(v)} share{'' if v == 1 else 's'} of {leg.symbol}"
        case "percent_of_cash":
            return f"{leg.symbol} with {_num(v)}% of your available cash (measured at the time of buying)"
    raise ValueError(leg.size.type)  # pragma: no cover


def trigger_text(t: Trigger) -> str:
    w = t.window
    match t.type:
        case "now":
            return "right away"
        case "price_at_or_below":
            return f"its price is at or below {_price(t.value)}"
        case "price_at_or_above":
            return f"its price is at or above {_price(t.value)}"
        case "drop_from_recent_high_pct":
            return f"it is at least {_num(t.value)}% below its highest close of the last {w} days"
        case "rise_from_recent_low_pct":
            return f"it is at least {_num(t.value)}% above its lowest close of the last {w} days"
        case "on_or_after_date":
            return f"it is {t.date} or later"
        case "above_moving_average":
            return f"its price is above its {w}-day average price"
        case "below_moving_average":
            return f"its price is below its {w}-day average price"
        case "rsi_below":
            return f"its {w}-day RSI is below {_num(t.value)}"
        case "rsi_above":
            return f"its {w}-day RSI is above {_num(t.value)}"
    raise ValueError(t.type)  # pragma: no cover


def exit_text(e: Exit) -> str:
    match e.type:
        case "take_profit_pct":
            return f"once it is {_num(e.value)}% above your buy price (take profit)"
        case "stop_loss_pct":
            return f"if it falls {_num(e.value)}% below your buy price (stop loss)"
        case "trailing_stop_pct":
            return f"if it falls {_num(e.value)}% from its highest price since you bought (trailing stop)"
        case "sell_at_peak":
            return peak_rule_text(e.sensitivity).removeprefix("sell ")
        case "price_at_or_above":
            return f"once its price reaches {_price(e.value)} or higher"
        case "price_at_or_below":
            return f"if its price falls to {_price(e.value)} or lower"
        case "after_days":
            return f"{_num(e.value)} days after buying"
        case "on_or_after_date":
            return f"on {e.date} (or the first check after it)"
        case "below_moving_average":
            return f"if its price falls below its {e.window}-day average price"
        case "rsi_above":
            return f"if its {e.window}-day RSI rises above {_num(e.value)}"
    raise ValueError(e.type)  # pragma: no cover


def render_readback(program: Program) -> list[str]:
    lines: list[str] = []
    for leg in program.legs:
        conds = [t for t in leg.entry if t.type != "now"]
        size = _size_text(leg, program.asset_class)
        if not conds:
            lines.append(f"Buy {size} right away.")
        elif len(conds) == 1:
            lines.append(f"Buy {size} when {trigger_text(conds[0])}.")
        else:
            lines.append(f"Buy {size} when all of these are true: " + "; ".join(trigger_text(t) for t in conds) + ".")
        if not leg.exits:
            lines.append(f"Hold {leg.symbol} with no sell rule: it stays until you sell it or change the plan.")
        for e in leg.exits:
            lines.append(f"Sell all of {leg.symbol} {exit_text(e)}.")
        if len(leg.exits) > 1:
            lines.append(f"{leg.symbol}: whichever sell rule happens first triggers the sale.")
        if leg.repeat:
            lines.append(f"After selling {leg.symbol}, buy it again the same way whenever the buy "
                         f"{'conditions are' if conds else 'rule is'} met again (from the next day).")
    return lines


# ---------------------------------------------------------------------------
# Offline keyword reader
# ---------------------------------------------------------------------------

_COMPANY_TICKERS = {
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "tesla": "TSLA", "amazon": "AMZN", "alphabet": "GOOGL",
    "google": "GOOGL", "meta": "META", "facebook": "META", "netflix": "NFLX", "intel": "INTC", "broadcom": "AVGO",
    "jpmorgan": "JPM", "jp morgan": "JPM", "walmart": "WMT", "coca-cola": "KO", "coca cola": "KO", "disney": "DIS",
    "boeing": "BA", "pfizer": "PFE", "exxon": "XOM", "chevron": "CVX", "costco": "COST", "berkshire": "BRK.B",
    "palantir": "PLTR", "salesforce": "CRM", "oracle": "ORCL", "adobe": "ADBE", "visa": "V", "mastercard": "MA",
    "mcdonald's": "MCD", "mcdonalds": "MCD", "starbucks": "SBUX", "nike": "NKE", "verizon": "VZ", "at&t": "T",
    "uber": "UBER", "airbnb": "ABNB", "coinbase": "COIN", "eli lilly": "LLY", "johnson & johnson": "JNJ",
    "s&p 500": "SPY", "s&p500": "SPY", "the s&p": "SPY", "nasdaq": "QQQ",
}
_COIN_NAMES = {
    "bitcoin cash": "BCH/USD", "bitcoin": "BTC/USD", "ethereum": "ETH/USD", "ether": "ETH/USD", "solana": "SOL/USD",
    "dogecoin": "DOGE/USD", "litecoin": "LTC/USD", "ripple": "XRP/USD", "avalanche": "AVAX/USD",
    "chainlink": "LINK/USD", "polkadot": "DOT/USD", "shiba inu": "SHIB/USD", "uniswap": "UNI/USD", "aave": "AAVE/USD",
}
# Upper-case words that look like tickers but are not, in plans people write.
_NOT_TICKERS = {"I", "A", "AN", "AND", "OR", "THE", "IT", "IF", "ETF", "USD", "RSI", "ATR", "SMA", "EMA", "MA", "AI",
                "ML", "CEO", "US", "USA", "IPO", "OK", "ATH", "EOD", "PM", "AM", "ET", "EST", "PST", "UTC", "DCA",
                "NYSE", "TP", "SL", "P", "L", "PNL", "YOLO", "ASAP", "FOMO", "TO", "AT", "OF", "IN", "ON", "MY",
                "BUY", "SELL", "HOLD", "NOW", "K", "M"}
_NUM = r"(\d[\d,]*(?:\.\d+)?|\.\d+)"
_SELL_WORDS = re.compile(r"\b(sell|sold|exit|get out|take (?:my )?profits?|stop[- ]?loss|cut (?:my |the )?loss|"
                         r"trailing|lock in|until|hold (?:it |them )?for|keep (?:it |them )?for|dump)\b")
_BUY_WORDS = re.compile(r"\b(buy|invest|put|purchase|grab|get (?:in|into|some)|spend|enter|start with)\b")
_UNSUPPORTED = [
    (r"\bshort(?:ing|s)?\b(?![- ]term)", "Short selling isn't supported: practice strategies only buy and sell what they own."),
    (r"\boptions?\b|\bcalls?\b(?= option)|\bputs?\b(?= option)", "Options aren't part of practice strategies; use the Options page."),
    (r"\bleverage|\bmargin\b", "Leverage and margin aren't supported."),
    (r"\bearnings\b|\bnews\b|\bheadline", "News and earnings triggers can't be executed exactly, so they were left out."),
    (r"\bhalf\b|\bpart of\b|\bpartial", "Selling part of a position isn't supported; each sell rule sells the whole position."),
    (r"\bevery (?:day|week|month|year)\b|\bdollar[- ]cost|\bdca\b", "Recurring buys (dollar-cost averaging) aren't supported yet."),
    (r"\bbuy more\b|\badd (?:more|to)\b|\baverage down\b", "Buying more of a symbol you already hold isn't supported (one position per symbol)."),
]


def _amount(num: str, suffix: str | None = None) -> float:
    v = float(num.replace(",", ""))
    return v * {"k": 1e3, "m": 1e6}.get((suffix or "").lower(), 1.0)


def _find_symbols(text: str, asset_class: str) -> tuple[list[tuple[int, str, str]], list[str], list[str]]:
    """[(position, symbol, matched text)] in order of first mention, wrong-asset-class mentions, shorted symbols."""
    low = text.lower()
    found: dict[str, tuple[int, str]] = {}
    other: list[str] = []
    shorted: list[str] = []

    def add(pos: int, sym: str, raw: str) -> None:
        # "short TSLA" / "bet against Tesla": never turn the target of a short into a buy.
        if re.search(r"\b(short(?:ing)?|short[- ]sell|bet against)\s+(?:some\s+|the\s+)?$", low[max(0, pos - 20): pos]):
            shorted.append(sym)
            return
        is_crypto = "/" in sym
        if is_crypto != (asset_class == "crypto"):
            other.append(sym)
            return
        if sym not in found or pos < found[sym][0]:
            found[sym] = (pos, raw)

    taken: list[tuple[int, int]] = []
    for names in (_COIN_NAMES, _COMPANY_TICKERS):
        for name, sym in sorted(names.items(), key=lambda kv: -len(kv[0])):
            for m in re.finditer(rf"(?<![\w$]){re.escape(name)}(?!\w)", low):
                if any(a <= m.start() < b for a, b in taken):
                    continue  # "bitcoin cash" already claimed this text
                taken.append((m.start(), m.end()))
                add(m.start(), sym, m.group(0))
    for m in re.finditer(r"\$([A-Za-z]{1,5}(?:\.[A-Za-z])?)\b|\b([A-Z]{2,10}[/-](?:USD|USDT|USDC))\b|"
                         r"\b([A-Z]{1,5}(?:\.[A-Z])?)\b", text):
        raw = m.group(1) or m.group(2) or m.group(3)
        if m.group(3) and raw in _NOT_TICKERS:
            continue
        if any(a <= m.start() < b for a, b in taken):
            continue
        add(m.start(), normalize_symbol(raw), m.group(0))
    # Lower-case coin tickers ("btc", "eth"), skipping ones that are ordinary English words.
    for coin in KNOWN_CRYPTO - {"LINK", "UNI", "DOT"}:
        for m in re.finditer(rf"\b{coin.lower()}\b", low):
            add(m.start(), f"{coin}/USD", m.group(0))
    ordered = sorted(((pos, sym, raw) for sym, (pos, raw) in found.items()), key=lambda x: x[0])
    found_syms = {sym for _, sym, _ in ordered}
    return ordered, list(dict.fromkeys(other)), [x for x in dict.fromkeys(shorted) if x not in found_syms]


def _clauses(text: str) -> list[tuple[str, str]]:
    """Split into (kind, text) with kind in {"entry", "exit"}.

    Sentences split on '.', ';', newlines and 'then'; inside a sentence that both
    buys and sells, the part from the first sell word on is the exit part.
    """
    parts = re.split(r"(?<!\d)\.(?=\s|$)|[;!?\n]+|,?\s*\bthen\b|,?\s+\band\s+(?=(?:sell|exit|get out|take|stop|cut|"
                     r"hold|keep|lock)\b)", text.lower())
    out: list[tuple[str, str]] = []
    last = "entry"
    for part in (p.strip(" ,") for p in parts if p and p.strip(" ,")):
        sell, buy = _SELL_WORDS.search(part), _BUY_WORDS.search(part)
        if sell and buy and buy.start() < sell.start():
            out += [("entry", part[: sell.start()]), ("exit", part[sell.start():])]
            last = "exit"
        elif sell:
            out.append(("exit", part))
            last = "exit"
        elif buy:
            out.append(("entry", part))
            last = "entry"
        else:
            out.append((last, part))
    return out


def _consume(pattern: str, text: str) -> tuple[list[re.Match], str]:
    """All matches of ``pattern``, and the text with them blanked out (so one phrase maps to one rule)."""
    matches = list(re.finditer(pattern, text))
    for m in matches:
        text = text[: m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    return matches, text


def _parse_entry(text: str, assumptions: list[str]) -> list[Trigger]:
    out: list[Trigger] = []
    ms, text = _consume(rf"rsi(?:\s*\(\d+\))?\s*(?:is\s+|goes\s+|falls\s+|drops\s+)?(below|under|<|above|over|>)\s*{_NUM}", text)
    out += [Trigger(type="rsi_below" if m.group(1) in ("below", "under", "<") else "rsi_above",
                    value=_amount(m.group(2))) for m in ms]
    ms, text = _consume(r"\boversold\b", text)
    if ms:
        out.append(Trigger(type="rsi_below", value=30))
        assumptions.append("'Oversold' means RSI below 30 (Wilder's standard level).")
    ms, text = _consume(r"(above|below|under)\s+(?:its|the)\s+(\d+)[- ]day\s*(?:moving\s+)?(?:average|ma|sma)?", text)
    out += [Trigger(type="above_moving_average" if m.group(1) == "above" else "below_moving_average",
                    window=int(m.group(2))) for m in ms]
    ms, text = _consume(r"(?:on or after|starting|from|after|on)\s+(\d{4}-\d{2}-\d{2})", text)
    out += [Trigger(type="on_or_after_date", date=m.group(1)) for m in ms]
    ms, text = _consume(rf"(?:drops?|dips?|falls?|pulls? back|is down|declines?|comes? down)\s+(?:by\s+)?{_NUM}\s*%"
                        rf"(?:\s+(?:from|off)\s+(?:its\s+)?(?:(\d+)[- ]day\s+)?(?:high|peak|top))?", text)
    out += [Trigger(type="drop_from_recent_high_pct", value=_amount(m.group(1)),
                    window=int(m.group(2)) if m.group(2) else None) for m in ms]
    ms, text = _consume(rf"(?:rises?|rallies|is up|gains?|bounces?|climbs?)\s+(?:by\s+)?{_NUM}\s*%", text)
    out += [Trigger(type="rise_from_recent_low_pct", value=_amount(m.group(1))) for m in ms]
    ms, text = _consume(rf"(?:drops?|dips?|falls?|gets?|goes|comes?)\s+(?:down\s+)?(?:to|below|under)\s+\$\s?{_NUM}|"
                        rf"(?:at or below|below|under|<=?|at)\s+\$\s?{_NUM}", text)
    for m in ms:
        out.append(Trigger(type="price_at_or_below", value=_amount(m.group(1) or m.group(2))))
        if m.group(0).startswith("at "):
            assumptions.append(f"'At ${m.group(2)}' is read as: buy once the price is at or below ${m.group(2)}.")
    ms, text = _consume(rf"(?:above|over|breaks?(?: out)? (?:above|over)|rises? (?:to|above)|goes (?:above|over)|"
                        rf"at or above|>=?)\s+\$\s?{_NUM}", text)
    out += [Trigger(type="price_at_or_above", value=_amount(m.group(1))) for m in ms]
    return out


def _parse_exits(text: str, assumptions: list[str]) -> list[Exit]:
    out: list[Exit] = []
    # Trailing stops first: "falls 10% from its peak" is a trailing stop, not sell_at_peak.
    ms, text = _consume(rf"trailing(?:\s+stop)?(?:\s+(?:loss\s+)?(?:of|at))?\s*{_NUM}\s*%|{_NUM}\s*%\s*trailing(?:\s+stop)?|"
                        rf"(?:drops?|falls?|is down|declines?|pulls? back)\s+(?:by\s+)?{_NUM}\s*%\s+(?:from|off)\s+"
                        rf"(?:its\s+)?(?:high|peak|top)", text)
    out += [Exit(type="trailing_stop_pct", value=_amount(next(g for g in m.groups() if g))) for m in ms]
    ms, text = _consume(r"\b(?:peak(?:s|ed)?|top(?:s|ped)?|high point|about to (?:drop|fall|crash|turn)|"
                        r"before it (?:drops|falls|crashes|turns)|starts? (?:to )?(?:drop|fall|turn|decline)|"
                        r"turns? down|rolls? over)\b", text)
    if ms:
        sens = ("tight" if re.search(r"\b(quick(?:ly)?|tight|early|protect)\b", text) else
                "loose" if re.search(r"\b(loose|room|let it run|patient)\b", text) else None)
        out.append(Exit(type="sell_at_peak", sensitivity=sens))
    ms, text = _consume(rf"stop[- ]?loss(?:\s+(?:of|at))?\s*{_NUM}\s*%|{_NUM}\s*%\s*stop(?:[- ]?loss)?|"
                        rf"cut (?:my |the )?loss(?:es)?\s+at\s*{_NUM}\s*%|"
                        rf"(?:drops?|falls?|loses?|is down|declines?|goes down)\s+(?:by\s+)?(?:more than\s+)?{_NUM}\s*%|"
                        rf"(?:lose|down)\s+{_NUM}\s*%", text)
    for m in ms:
        out.append(Exit(type="stop_loss_pct", value=_amount(next(g for g in m.groups() if g))))
        if re.match(r"(?:drops?|falls?|loses?|is down|declines?|goes down|lose|down)\b", m.group(0)):
            assumptions.append(f"'{m.group(0).strip()}' is measured from your buy price (a stop loss).")
    ms, text = _consume(rf"take[- ]?(?:my\s+)?profits?(?:\s+(?:of|at))?\s*{_NUM}\s*%|{_NUM}\s*%\s*(?:profit|gain)|"
                        rf"(?:rises?|gains?|is up|goes up|climbs?|increases?|up)\s+(?:by\s+)?{_NUM}\s*%", text)
    out += [Exit(type="take_profit_pct", value=_amount(next(g for g in m.groups() if g))) for m in ms]
    ms, text = _consume(rf"(?:falls?|drops?|goes|gets?)\s+(?:down\s+)?(?:below|under|to)\s+\$\s?{_NUM}|"
                        rf"(?:below|under)\s+\$\s?{_NUM}", text)
    out += [Exit(type="price_at_or_below", value=_amount(m.group(1) or m.group(2))) for m in ms]
    ms, text = _consume(rf"(?:hits?|reaches?|gets? to|goes (?:above|over|to)|above|over|at)\s+\$\s?{_NUM}", text)
    out += [Exit(type="price_at_or_above", value=_amount(m.group(1))) for m in ms]
    ms, text = _consume(rf"(?:after|in|for)\s+{_NUM}\s*(days?|weeks?|months?|years?)\b", text)
    for m in ms:
        unit = m.group(2).rstrip("s")
        days = round(_amount(m.group(1)) * {"day": 1, "week": 7, "month": 30, "year": 365}[unit])
        out.append(Exit(type="after_days", value=days))
        if unit != "day":
            assumptions.append(f"{m.group(1)} {m.group(2)} = {days} calendar days.")
    ms, text = _consume(r"(?:on|by|after)\s+(\d{4}-\d{2}-\d{2})", text)
    out += [Exit(type="on_or_after_date", date=m.group(1)) for m in ms]
    ms, text = _consume(r"(?:below|under)\s+(?:its|the)\s+(\d+)[- ]day\s*(?:moving\s+)?(?:average|ma|sma)?", text)
    out += [Exit(type="below_moving_average", window=int(m.group(1))) for m in ms]
    ms, text = _consume(rf"rsi(?:\s*\(\d+\))?\s*(?:is\s+|goes\s+|rises\s+)?(?:above|over|>)\s*{_NUM}", text)
    out += [Exit(type="rsi_above", value=_amount(m.group(1))) for m in ms]
    ms, text = _consume(r"\boverbought\b", text)
    if ms:
        out.append(Exit(type="rsi_above", value=70))
        assumptions.append("'Overbought' means RSI above 70 (Wilder's standard level).")
    return out


def _parse_sizes(text: str, symbols: list[tuple[int, str, str]], asset_class: str) -> list[tuple[int, Size]]:
    """Every size mentioned, with its position in the text."""
    low = text.lower()
    out: list[tuple[int, Size]] = []
    for m in re.finditer(rf"{_NUM}\s*%\s*of\s+(?:my\s+|the\s+|our\s+)?(?:available\s+)?"
                         rf"(?:cash|money|account|portfolio|buying power|balance|funds)", low):
        out.append((m.start(), Size(type="percent_of_cash", value=_amount(m.group(1)))))
    dollar = rf"\$\s?{_NUM}\s*(k|m)?\b(?!\s*(?:a|per)\s+(?:share|coin))|{_NUM}\s*(k|m)?\s*(?:dollars|usd|bucks)\b"
    for m in re.finditer(dollar, low):
        before = low[max(0, m.start() - 25): m.start()]
        # "$150" after "below/above/at/hits/reaches" is a price condition, not an amount.
        if re.search(r"(below|under|above|over|at|to|hits?|reaches?|than|price)\s*$", before):
            continue
        num, suffix = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        out.append((m.start(), Size(type="dollars", value=_amount(num, suffix))))
    unit_words = ["shares?", "coins?", "units?"] + [re.escape(raw.lower()) for _, _, raw in symbols]
    for m in re.finditer(rf"(?<![\$\d.,]){_NUM}\s+(?:{'|'.join(unit_words)})\b", low):
        if re.match(r"\s*%", low[m.end():]):
            continue
        out.append((m.start(), Size(type="shares", value=_amount(m.group(1)))))
    return sorted(out, key=lambda x: x[0])


def compile_with_rules(text: str, asset_class: str) -> Program:
    """Deterministic keyword reader for simple plans (used when no LLM is configured)."""
    assumptions = ["Read by the offline keyword reader, which only understands simple plans. Check every line below."]
    unsupported: list[str] = []
    low = text.lower()
    for pattern, message in _UNSUPPORTED:
        if re.search(pattern, low):
            unsupported.append(message)

    symbols, other, shorted = _find_symbols(text, asset_class)
    for sym in shorted:
        unsupported.append(f"Shorting {sym} isn't supported, so it was left out.")
    for sym in other:
        page = "Crypto" if "/" in sym else "Stocks"
        unsupported.append(f"{sym} belongs on the {page} page, so it was left out.")
    if not symbols:
        kind = "a crypto coin (e.g. BTC or bitcoin)" if asset_class == "crypto" else "a stock (e.g. AAPL or Apple)"
        hint = f" {', '.join(other)} {'is' if len(other) == 1 else 'are'} traded on the other page." if other else ""
        raise ValueError(f"Couldn't find {kind} in your plan. Name it by ticker or name.{hint}")

    entry: list[Trigger] = []
    exits: list[Exit] = []
    for kind, clause in _clauses(text):
        if kind == "entry":
            entry += _parse_entry(clause, assumptions)
        else:
            exits += _parse_exits(clause, assumptions)
    # A sell rule written twice (e.g. "stop loss 10%... sell if it drops 10%") is one rule.
    exits = list({e.model_dump_json(): e for e in exits}.values())
    entry = list({t.model_dump_json(): t for t in entry}.values())
    repeat = bool(re.search(r"\b(again|every time|each time|repeat(?:edly)?|over and over|keep (?:doing|trading) it)\b", low))

    sizes = _parse_sizes(text, symbols, asset_class)
    legs: list[Leg] = []
    for k, (_pos, sym, _raw) in enumerate(symbols):
        if not sizes:
            size = Size(type="dollars", value=DEFAULT_DOLLARS)
            assumptions.append(f"You didn't say how much to put in {sym}, so the plan uses {_money(DEFAULT_DOLLARS)}. "
                               "Edit it before starting.")
        elif len(sizes) >= len(symbols):
            size = sizes[k][1]
        else:
            size = sizes[min(k, len(sizes) - 1)][1]
            if len(symbols) > 1:
                assumptions.append(f"Used the same amount for {sym} as the amount you gave.")
        legs.append(Leg(symbol=sym, size=size, entry=list(entry), exits=list(exits), repeat=repeat))
    if len(symbols) > 1 and (entry or exits):
        assumptions.append("The buy and sell rules apply to each symbol separately.")
    return Program(asset_class=asset_class, legs=legs, unsupported=unsupported, assumptions=assumptions)
