// Shapes returned by the Central Trading API (backend/central_trading/api).

export type TierId = "free" | "pro" | "elite";

export interface Tier {
  id: TierId;
  name: string;
  price_usd: number;
  tagline: string;
  chat_messages_per_day: number | null;
  max_strategies: number | null;
  ml_signals: boolean;
  live_trading: boolean;
  features: string[];
  is_paid: boolean;
}

export interface AppConfig {
  app_name: string;
  flags: {
    paid_subscriptions: boolean;
    performance_fee: boolean;
    crypto_trading: boolean;
    bank_linking: boolean;
    live_trading: boolean;
    google_auth: boolean;
    trading_kill_switch: boolean;
  };
  providers: { payments: string; banking: string; llm: string };
  tiers: Tier[];
  default_performance_fee_pct: number;
}

export interface User {
  id: string;
  email: string;
  display_name: string;
  tier: TierId;
  is_master: boolean;
  is_vip: boolean;
  fee_pct: number;
  has_password: boolean;
  google_linked: boolean;
  trading_halted: boolean;
  created_at: string;
}

export interface AuthResult {
  status: "active" | "updated" | "payment_required";
  token: string | null;
  user: User | null;
  checkout_url: string | null;
}

export interface Conversation {
  id: string;
  title: string;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
}

export interface StrategySpec {
  name: string;
  summary: string;
  symbols: string[];
  style: string;
  risk_level: string;
  horizon: string;
  use_sentiment: boolean;
  use_ml: boolean;
  allow_short: boolean;
  max_drawdown_pct: number;
  stop_loss_atr: number;
}

export interface Strategy {
  id: string;
  name: string;
  prompt: string;
  spec: StrategySpec;
  status: "draft" | "active" | "paused";
  backtest_count: number;
  created_at: string;
  last_rebalanced_at: string | null;
  parser?: "llm" | "rules";
}

export interface Metrics {
  total_return: number;
  cagr: number;
  ann_vol: number;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  calmar: number;
  psr: number;
  win_rate: number;
  profit_factor: number;
  num_trades: number;
  exposure: number;
  avg_invested?: number;
}

export interface Relative {
  psr_vs_benchmark: number;
  information_ratio: number;
  excess_cagr: number;
  beta: number;
}

export interface PredictionGate {
  open: boolean;
  auc: number | null;
  calls: number;
  share_open: number;
}

export interface Backtest {
  id: string;
  metrics: Metrics;
  benchmark: Metrics;
  equity_curve: { date: string; equity: number; benchmark: number; drawdown: number; gross: number }[];
  trades: { symbol: string; entry_date: string; exit_date: string; pnl: number; return: number; open: boolean }[];
  targets: { symbol: string; units: number; weight: number; forecast: number; price: number }[];
  events: { date: string; type: string; symbol: string }[];
  deflated_sharpe: number;
  trials: number;
  rules: string[];
  total_costs: number;
  turnover: number;
  halted: boolean;
  period: { start: string | null; end: string | null };
  relative?: Relative;
  kill_switch_trips?: number;
  prediction_gate?: PredictionGate | null;
}

export interface TrackRecord {
  calls: number;
  accuracy?: number;
  base_rate?: number;
  auc?: number;
  confident_calls?: number;
  confident_accuracy?: number | null;
}

export interface Prediction {
  symbol: string;
  as_of: string;
  prob_up: number;
  bet_size: number;
  horizon_days: number;
  move_pct: number;
  drivers: { factor: string; effect: number }[];
  snapshot: {
    return_1m: number; return_3m: number; rsi: number; volatility_annual: number;
    news_sentiment: number; news_last_week: number; market_return_1m: number;
  };
  track_record: TrackRecord;
  news_since: string | null;
}

export interface PredictionsResponse {
  predictions: Prediction[];
  overall: TrackRecord;
  trading_on_predictions: boolean;
  gate: { min_auc: number; min_calls: number };
  history_start: string;
}

export interface Order {
  id: string;
  symbol: string;
  side: "buy" | "sell";
  qty: number;
  notional: number;
  status: string;
  reason: string | null;
  broker: string;
  created_at: string;
}

export interface AccountSummary {
  broker: string;
  is_paper: boolean;
  account: { equity: number; cash: number; buying_power: number };
  positions: { symbol: string; qty: number; avg_price: number; market_value: number; unrealized_pl: number }[];
}

export interface MarketSnapshot {
  symbol: string;
  last: number;
  history: { date: string; close: number }[];
  sentiment: {
    sentiment: number;
    articles: number;
    headlines: { title: string; source: string; published_at: string; sentiment: number | null; event: string | null; url: string }[];
  } | null;
}
