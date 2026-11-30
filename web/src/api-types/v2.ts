// Shapes returned by the v2 trading API (backend/central_trading/api/routers/
// {markets,auto,practice,strategy_chat,portfolio,options}.py and their services).
// Units: fields named *_pct are already percentages (4.2 = 4.2%) unless noted;
// vols, premiums, track-record and backtest metrics are fractions (0.042 = 4.2%).

export type AssetClass = "stocks" | "crypto";
export type RiskLevel = "conservative" | "moderate" | "aggressive";

// ---- markets ---------------------------------------------------------------
export interface Driver {
  factor: string;
  value: number;
  effect: "+" | "-";
}

export interface Pick {
  symbol: string;
  name?: string | null;
  score: number;
  rank: number;
  percentile: number; // 0-100
  expected_edge_annual: number | null;
  drivers: Driver[];
}

export interface MarketRow {
  symbol: string;
  name: string | null;
  exchange: string | null;
  price: number | null;
  change_pct: number | null; // percent
  volume: number | null;
  dollar_volume: number | null;
  prev_close: number | null;
  options_enabled: boolean;
  score: number | null;
  rank: number | null;
}

export interface MarketPage {
  as_of: string;
  asset_class: AssetClass;
  total: number;
  model_ranked: boolean;
  rows: MarketRow[];
}

export type MarketSort = "dollar_volume" | "change_pct" | "price" | "volume" | "score" | "symbol";
export type QuoteRange = "1D" | "1W" | "1M" | "1Y" | "5Y";

export interface Quote {
  symbol: string;
  name: string;
  asset_class: AssetClass;
  price: number;
  change_pct: number | null;
  prev_close: number | null;
  options_enabled: boolean;
  points: { t: string; price: number }[];
  pick: Pick | null;
}

// ---- auto-traders ------------------------------------------------------------
export interface TrackRecord {
  mean_ic?: number | null;
  t_stat?: number | null;
  hit_rate?: number | null;
  periods?: number;
  long_short_annual?: number;
  top_minus_universe_annual?: number;
  top_beat_universe_rate?: number;
  top_return_annual?: number;
  universe_return_annual?: number;
}

export interface Regime {
  risk_on: boolean;
  btc_28d: number | null;
  btc_vs_ma50: number | null;
  exposure?: number;
  rule?: string;
  reason?: string;
}

export interface BacktestMetrics {
  days?: number;
  years?: number;
  total_return?: number;
  cagr?: number | null;
  vol?: number | null;
  sharpe?: number | null;
  max_drawdown?: number;
  excess_cagr_vs_benchmark?: number;
  excess_cagr_vs_universe?: number;
}

interface RunMeta {
  asset_class: AssetClass;
  running: boolean;
  stale: boolean;
  run_id: string | null;
  created_at: string | null;
  error: string | null;
  message?: string;
}

export interface ModelPicks extends RunMeta {
  as_of: string | null;
  model_used: "ml_ensemble" | "factor_rules" | "index" | null;
  skill: boolean;
  ml_skill?: boolean;
  factor_skill?: boolean;
  /** Index mode: no method has beaten the market, so the trader holds this fund. */
  index_symbol?: string;
  index_name?: string;
  index_reason?: string;
  universe_size: number;
  models: { name: string; mean_ic: number | null; t_stat: number | null }[];
  track_record: TrackRecord;
  picks: Pick[];
  regime?: Regime;
  benchmark?: string;
  horizon_days?: number;
  backtest_summary?: { metrics: BacktestMetrics; benchmark_metrics: BacktestMetrics; universe_metrics: BacktestMetrics };
}

export interface ModelBacktest extends RunMeta {
  as_of: string | null;
  curve: { date: string; equity: number; benchmark: number | null; universe?: number | null }[];
  metrics: BacktestMetrics;
  benchmark_metrics: BacktestMetrics;
  universe_metrics?: BacktestMetrics;
  benchmark?: string;
  notes: string[];
  comparison?: Record<string, BacktestMetrics>;
}

export interface AutoTraderSettings {
  allocation: number;
  risk_level: RiskLevel;
  max_positions: number;
  max_position_pct: number;
  exclude: string[];
  rebalance_days: number;
}

export interface TraderHolding {
  symbol: string;
  qty: number;
  price: number | null;
  value: number | null;
  weight: number | null; // fraction
  avg_cost: number | null;
  pnl: number | null;
  rank: number | null;
  percentile: number | null;
  drivers: Driver[];
}

export interface Order {
  id: string;
  symbol: string;
  side: "buy" | "sell";
  qty: number;
  notional: number;
  price?: number | null;
  status: string;
  reason: string | null;
  broker: string;
  created_at: string | null;
}

export interface AutoTrader {
  id: string;
  asset_class: AssetClass;
  status: "active" | "paused" | "stopped" | string;
  settings: AutoTraderSettings;
  holdings: TraderHolding[];
  value: number;
  cash: number;
  equity: number;
  started_value: number;
  pnl: number;
  pnl_pct: number | null; // percent
  vol_target: number;
  created_at: string | null;
  last_rebalanced_at: string | null;
  next_rebalance_due: boolean;
  orders?: Order[];
  message?: string;
}

// ---- practice ----------------------------------------------------------------
export interface Program {
  asset_class: AssetClass;
  legs: {
    symbol: string;
    action: "buy";
    size: { type: "dollars" | "percent_of_cash" | "shares"; value: number };
    entry: { type: string; value?: number | null; window?: number | null; date?: string | null }[];
    exits: { type: string; value?: number | null; window?: number | null; date?: string | null; sensitivity?: string | null }[];
    repeat: boolean;
  }[];
  readback: string[];
  unsupported: string[];
  assumptions: string[];
}

export interface CompileResult {
  program: Program;
  readback: string[];
  unsupported: string[];
  assumptions: string[];
  compiler?: string;
}

export interface LegState {
  symbol: string;
  status: "waiting" | "holding" | "sold";
  qty: number;
  entry_price?: number;
  entry_date?: string;
  exit_price?: number;
  exit_date?: string;
  exit_reason?: string;
  realized_pnl?: number;
  last_price?: number;
  last_error?: string;
}

export interface PracticeBacktest {
  as_of: string;
  years?: number;
  period: { start: string; end: string };
  curve: { date: string; equity: number; buy_hold: number }[];
  trades: { symbol: string; side: string; date: string; price: number; qty: number; reason: string }[];
  summary: {
    start_value: number;
    end_value: number;
    return_pct: number;
    buy_hold_return_pct: number;
    max_drawdown: number; // fraction
    buy_hold_max_drawdown?: number;
    trades: number;
  };
  notes: string[];
}

export interface PracticeStrategy {
  id: string;
  name: string;
  asset_class: AssetClass;
  instructions: string;
  program: Program;
  status: "draft" | "active" | "paused" | "finished" | string;
  state: Record<string, LegState>;
  backtest: PracticeBacktest | null;
  created_at: string;
  last_run_at: string | null;
}

export interface PracticeDetail extends PracticeStrategy {
  orders: Order[];
  legs: {
    symbol: string;
    status: string | null;
    qty: number;
    entry_price: number | null;
    realized_pnl: number;
    exit_reason: string | null;
    last_error: string | null;
    price?: number;
    value?: number;
    unrealized_pnl?: number;
    unrealized_pnl_pct?: number;
  }[];
  totals: { invested: number; value: number; unrealized_pnl: number; realized_pnl: number };
}

// ---- strategy chat -------------------------------------------------------------
export type ChatTarget = "practice" | "auto";

export interface Proposal {
  id: string;
  target_type: ChatTarget;
  target_id: string;
  summary: string;
  changes: string[];
  payload: Record<string, unknown>;
  status: "pending" | "applied" | "dismissed" | string;
  created_at: string;
}

export interface StrategyChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  proposal_id: string | null;
  proposal: Proposal | null;
  created_at: string;
}

// ---- portfolio -------------------------------------------------------------------
export interface ManagedBy {
  type: "auto" | "practice" | "strategy";
  id: string;
  name: string;
}

export interface PortfolioPosition {
  symbol: string;
  asset_class: AssetClass | string;
  qty: number;
  avg_price: number;
  price: number;
  market_value: number;
  unrealized_pl: number;
  unrealized_pl_pct: number; // percent
  managed_by: ManagedBy | null;
}

export interface PortfolioSummary {
  broker: string;
  is_paper: boolean;
  as_of: string;
  equity: number;
  cash: number;
  buying_power: number;
  invested: number;
  unrealized_pl: number;
  day_change: number;
  day_change_pct: number; // percent
  positions: PortfolioPosition[];
  strategies_running: number;
  running: (ManagedBy & { asset_class: AssetClass | null })[];
  market_open: boolean;
}

export interface ActivityOrder extends Order {
  asset_class: string;
  broker_order_id: string | null;
  strategy: ManagedBy | null;
  cash_out: boolean;
}

export type HistoryRange = "1D" | "1W" | "1M" | "3M" | "1Y" | "ALL";

export interface PortfolioHistory {
  range: HistoryRange;
  source: string;
  points: { t: string; equity: number }[];
  start_equity: number | null;
  end_equity: number | null;
  change: number;
  change_pct: number;
}

export interface CashOutResult {
  orders: ActivityOrder[];
  blocked: boolean;
  paused: Record<string, number>;
  cash: number;
  equity: number;
  message: string;
}

export type PortfolioEvent =
  | ({ type: "tick"; ts: string } & PortfolioSummary)
  | { type: "activity"; order: ActivityOrder }
  | { type: "error"; message: string; fatal: boolean };

// ---- options -------------------------------------------------------------------
export interface NoAutoTrader {
  available: false;
  reason: string;
}

export type OptionsSignal = "options rich" | "fair" | "options cheap" | "no data";

export interface ScanRow {
  symbol: string;
  name?: string;
  price: number;
  atm_iv: number | null;
  iv_source?: string;
  iv_dte?: number | null;
  forecast_vol: number | null;
  forecast_model?: string;
  premium: number | null;
  signal: OptionsSignal;
  signal_text?: string;
}

export interface ScanResult {
  as_of: string;
  data_source: "live" | "synthetic";
  universe_size: number;
  count: number;
  counts: Record<string, number>;
  rows: ScanRow[];
  market?: { vix: number | null; vix3m: number | null; term_structure: string | null };
  method?: string;
  notes?: string[];
  auto_trader: NoAutoTrader;
}

export interface OptionLeg {
  symbol: string;
  kind: "C" | "P";
  strike: number;
  expiry: string;
  bid: number | null;
  ask: number | null;
  mid: number | null;
  iv: number | null;
  delta: number | null;
  side: "buy" | "sell";
  ratio_qty: number;
  position_intent: string;
}

export interface Candidate {
  structure: string;
  source: string;
  underlying: string;
  expiry: string;
  dte: number;
  legs: OptionLeg[];
  width: number;
  credit_mid: number;
  credit_natural: number;
  max_profit: number;
  max_loss: number;
  breakeven: number;
  chance_of_profit: number | null;
  meets_min_credit: boolean;
  management: { text: string; exit_by: string };
  sizing: { text: string };
  order: { symbol: string; intent: "open"; qty: number; limit_price: number; legs: { symbol: string; side: "buy" | "sell"; ratio_qty: number }[] };
  explanation: string[];
}

export interface Outlook {
  symbol: string;
  as_of: string;
  data_source: string;
  price: number;
  volatility: ScanRow;
  term_structure: { vix: number | null; vix3m: number | null; state: string | null; text?: string; scope?: string };
  decision: { sell_premium: boolean; reasons: string[]; rule: string } | null;
  candidate: Candidate | null;
  candidate_note: string | null;
  accuracy: { days?: number; summary?: string; model_name?: string; beats_naive?: boolean; error?: string };
  research_note: string;
  auto_trader: NoAutoTrader;
}

export interface TradeResult {
  status: string;
  reason: string | null;
  structure: string;
  qty: number;
  requested_qty: number;
  is_paper: boolean;
  broker: string;
  risk: { max_loss: number; max_profit: number | null; breakevens: number[] } | null;
  notes: string[];
}

export interface OptionPositions {
  connected: boolean;
  broker: string;
  is_paper: boolean;
  account: { options_level: number; can_trade_spreads: boolean } | null;
  positions: { symbol: string; underlying: string; expiry: string; dte: number; kind: string; strike: number; qty: number; side: string; market_value: number; unrealized_pl: number }[];
  groups: { underlying: string; expiry: string; dte: number; legs: string[]; market_value: number; unrealized_pl: number }[];
  message?: string;
}

export interface ResearchMetrics {
  cagr?: number | null;
  sharpe?: number | null;
  max_drawdown?: number | null;
  trades?: number | null;
}

export interface Research {
  symbol: string;
  data_source: string;
  period: { start: string; end: string } | null;
  strategies: { id: string; name: string; description: string; metrics?: ResearchMetrics; curve?: { date: string; equity: number }[]; error?: string }[];
  benchmark: { name: string; metrics: ResearchMetrics; curve: { date: string; equity: number }[] } | null;
  notes: string[];
  documented_results: { period: string; strategies: ({ name: string } & ResearchMetrics)[] };
  validation: {
    put_index: { what: string; period: string; simulated: { cagr: number; max_drawdown: number }; actual: { cagr: number; max_drawdown: number }; monthly_return_correlation: number };
  };
  conclusion: string[];
}
