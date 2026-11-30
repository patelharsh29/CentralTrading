// Number formatting for the v2 pages. Every helper tolerates null/undefined
// (rendered as an em dash) because live data routinely has gaps.

const DASH = "—";
const ok = (x: number | null | undefined): x is number => typeof x === "number" && Number.isFinite(x);

export const f = {
  money(x: number | null | undefined, digits = 2): string {
    if (!ok(x)) return DASH;
    return x.toLocaleString(undefined, { style: "currency", currency: "USD", minimumFractionDigits: digits, maximumFractionDigits: digits });
  },
  /** Signed money: +$12.34 / -$5.00 */
  smoney(x: number | null | undefined): string {
    if (!ok(x)) return DASH;
    return `${x >= 0 ? "+" : "-"}${f.money(Math.abs(x))}`;
  },
  price(x: number | null | undefined): string {
    if (!ok(x)) return DASH;
    const digits = Math.abs(x) < 1 ? 4 : 2;
    return f.money(x, digits);
  },
  /** A value that is already a percentage (4.2 -> "4.2%"). */
  pct(x: number | null | undefined, digits = 1, signed = false): string {
    if (!ok(x)) return DASH;
    return `${signed && x > 0 ? "+" : ""}${x.toFixed(digits)}%`;
  },
  /** A fraction (0.042 -> "4.2%"). */
  frac(x: number | null | undefined, digits = 1, signed = false): string {
    return ok(x) ? f.pct(x * 100, digits, signed) : DASH;
  },
  qty(x: number | null | undefined): string {
    if (!ok(x)) return DASH;
    return x.toLocaleString(undefined, { maximumFractionDigits: Math.abs(x) < 1 ? 6 : 4 });
  },
  compact(x: number | null | undefined): string {
    if (!ok(x)) return DASH;
    return x.toLocaleString(undefined, { notation: "compact", maximumFractionDigits: 1 });
  },
  date(iso: string | null | undefined): string {
    if (!iso) return DASH;
    // A date-only string ("2026-11-30") is a calendar day, but `new Date()`
    // reads it as midnight UTC, which is the previous evening in the Americas.
    const day = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
    const d = day ? new Date(+day[1], +day[2] - 1, +day[3]) : new Date(iso);
    return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  },
  datetime(iso: string | null | undefined): string {
    if (!iso) return DASH;
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  },
};

/** CSS class for a gain/loss number. */
export const tone = (x: number | null | undefined) => (!ok(x) || x === 0 ? "" : x > 0 ? "gain" : "loss");

/** Plain-English names for the model's features (ml/stocks.py, ml/crypto.py). */
const FACTOR_NAMES: Record<string, string> = {
  mom_12_1: "12-mo momentum",
  mom_6_1: "6-mo momentum",
  rev_1m: "1-mo reversal",
  rev_1w: "1-wk reversal",
  high_52w: "near 52-wk high",
  vol_60: "volatility",
  idio_vol_60: "stock-specific vol",
  beta_252: "market beta",
  max_ret_21: "biggest recent jump",
  amihud_21: "illiquidity",
  log_dollar_vol_21: "trading volume",
  dist_ma200: "vs 200-day average",
  volume_trend: "volume trend",
  r_1: "1-day return",
  r_7: "7-day return",
  r_14: "14-day return",
  r_28: "28-day return",
  vol_14: "14-day vol",
  vol_30: "30-day vol",
  volume_z_7: "volume surge",
  dist_high_30: "near 30-day high",
  btc_beta_60: "BTC beta",
  btc_r_7: "BTC 7-day",
  btc_r_28: "BTC 28-day",
  factor: "factor score",
};

export const factorName = (k: string) => FACTOR_NAMES[k] ?? k.replace(/_/g, " ");

export const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));
