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

