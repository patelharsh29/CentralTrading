// The AI auto-trader card at the top of the Stocks and Crypto pages:
// an honest explanation + start form when none is running, a live view when one is.

import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { api, ApiError } from "../api";
import type { AssetClass, AutoTrader, ModelBacktest, ModelPicks, RiskLevel } from "../api-types/v2";
import { errMsg, f, tone } from "../lib/format";
import LineChart from "./LineChart";
import StrategyChat from "./StrategyChat";
import { Drawer, ErrorBox, Expander, Skeleton, StatusBadge, useLoad } from "./ui";

const EXPLAIN: Record<AssetClass, string> = {
  stocks: "Ranks every liquid US stock every day with 7 machine-learning models plus proven factors, buys the top N, and sizes each by its forecast volatility.",
  crypto: "Ranks the most liquid coins every day with machine-learning models plus trend and momentum, holds the top N while bitcoin's trend is up, and sizes each by its forecast volatility.",
};

const NOUN: Record<AssetClass, string> = { stocks: "stock", crypto: "coin" };

export function trackRecordLine(m: ModelPicks, assetClass: AssetClass): string | null {
  const tr = m.track_record ?? {};
  if (tr.top_beat_universe_rate == null && tr.top_minus_universe_annual == null) return null;
  const parts: string[] = [];
  if (tr.top_beat_universe_rate != null) parts.push(`Past top picks beat the average ${NOUN[assetClass]} in ${Math.round(tr.top_beat_universe_rate * 100)}% of periods`);
  if (tr.top_minus_universe_annual != null) parts.push(`${f.frac(tr.top_minus_universe_annual, 1, true)}/yr edge`);
  return `${parts.join("; ")}${tr.periods ? ` (${tr.periods} out-of-sample periods)` : ""}.`;
}

interface Props {
  assetClass: AssetClass;
  model: ModelPicks | null;
  modelError: unknown;
  traders: AutoTrader[] | null;
  onChanged: () => void;
}

export default function AutoTraderCard({ assetClass, model, modelError, traders, onChanged }: Props) {
  const gated = modelError instanceof ApiError && modelError.status === 403;
  const running = (traders ?? []).find((t) => t.asset_class === assetClass && t.status !== "stopped");

  return (
    <section className="card accent">
      <div className="row spread" style={{ marginBottom: 8 }}>
        <h2 style={{ margin: 0 }}>AI auto-trader</h2>
        {model && !gated && (
          <span className={`badge ${model.model_used === "ml_ensemble" ? "green" : ""}`}>
            {modeLabel(model)}
          </span>
        )}
      </div>
      {assetClass === "crypto" && model?.regime && <RegimeBanner regime={model.regime} />}
      {gated ? (
        <div className="stack">
          <p className="muted" style={{ margin: 0 }}>{EXPLAIN[assetClass]}</p>
          <div className="notice row spread"><span>AI auto-traders are part of the Pro and Elite plans.</span><Link className="btn primary small" to="/app/plans">Upgrade</Link></div>
        </div>
      ) : running ? (
        <RunningView trader={running} onChanged={onChanged} />
      ) : (
        <StartView assetClass={assetClass} model={model} modelError={modelError} onStarted={onChanged} />
      )}
    </section>
  );
}

function RegimeBanner({ regime }: { regime: NonNullable<ModelPicks["regime"]> }) {
  return (
    <div className={regime.risk_on ? "notice" : "error"} style={{ marginBottom: 12, fontSize: 14 }}>
      <strong>{regime.risk_on ? "Risk-on" : "Risk-off"}</strong>: bitcoin {f.frac(regime.btc_28d, 1, true)} over 28 days,{" "}
      {regime.btc_vs_ma50 != null ? `${f.frac(Math.abs(regime.btc_vs_ma50), 1)} ${regime.btc_vs_ma50 >= 0 ? "above" : "below"} its 50-day average` : "50-day average unknown"}.{" "}
      {regime.risk_on ? "The auto-trader holds coins." : "The auto-trader holds fewer or no coins until the trend turns up."}
    </div>
  );
}

function StartView({ assetClass, model, modelError, onStarted }: { assetClass: AssetClass; model: ModelPicks | null; modelError: unknown; onStarted: () => void }) {
  const [amount, setAmount] = useState(10000);
  const [risk, setRisk] = useState<RiskLevel>("moderate");
  const [maxPos, setMaxPos] = useState(assetClass === "crypto" ? 8 : 15);
  const [exclude, setExclude] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState("");
  const line = model ? trackRecordLine(model, assetClass) : null;

  async function start(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const r = await api.post<AutoTrader>(`/auto/${assetClass}/start`, {
        settings: { allocation: amount, risk_level: risk, max_positions: maxPos, exclude: exclude.split(/[,\s]+/).map((s) => s.trim()).filter(Boolean) },
      });
      setMessage(r.message ?? "Auto-trader started.");
      onStarted();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <p className="muted" style={{ margin: 0 }}>{EXPLAIN[assetClass]}</p>
      {model?.model_used === "index" && (
        <div className="notice" style={{ fontSize: 14 }}>
          <strong>Index mode.</strong> {model.index_reason ?? `No model has beaten the market yet, so the auto-trader holds ${model.index_symbol}.`}{" "}
          It switches back to picking {assetClass === "crypto" ? "coins" : "stocks"} automatically once a model proves itself out of sample.
        </div>
      )}
      {line && <p style={{ margin: 0, fontSize: 14 }}>{line}</p>}
      {model?.error && <div className="notice">The last model update failed: {model.error}</div>}
      {modelError && !(modelError instanceof ApiError && modelError.status === 403) ? <ErrorBox error={modelError} /> : null}
      {model && <HowItWorks assetClass={assetClass} model={model} />}
      <form onSubmit={start} className="start-form">
        <div className="field">
          <label htmlFor={`amt-${assetClass}`}>Amount ($)</label>
          <input id={`amt-${assetClass}`} type="number" min={1} step={100} value={amount} onChange={(e) => setAmount(Number(e.target.value))} required />
        </div>
        <div className="field">
          <label htmlFor={`risk-${assetClass}`}>Risk</label>
          <select id={`risk-${assetClass}`} value={risk} onChange={(e) => setRisk(e.target.value as RiskLevel)}>
            <option value="conservative">Conservative</option>
            <option value="moderate">Moderate</option>
            <option value="aggressive">Aggressive</option>
          </select>
        </div>
        <div className="field">
          <label htmlFor={`max-${assetClass}`}>Max holdings: {maxPos}</label>
          <input id={`max-${assetClass}`} type="range" min={5} max={30} value={maxPos} onChange={(e) => setMaxPos(Number(e.target.value))} />
        </div>
        <div className="field">
          <label htmlFor={`ex-${assetClass}`}>Exclude symbols</label>
          <input id={`ex-${assetClass}`} value={exclude} onChange={(e) => setExclude(e.target.value.toUpperCase())} placeholder={assetClass === "crypto" ? "e.g. DOGE/USD" : "e.g. TSLA, XOM"} />
        </div>
        <button className="btn primary" disabled={busy || !(amount > 0)}>{busy ? "Starting…" : "Start auto-trader"}</button>
      </form>
      {message && <div className="notice">{message}</div>}
      {error ? <ErrorBox error={error} /> : null}
    </div>
  );
}

function HowItWorks({ assetClass, model }: { assetClass: AssetClass; model: ModelPicks }) {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <Expander title="How it works" onToggle={(o) => o && setOpen(true)}>
        <div className="stack">
          <p className="muted" style={{ margin: 0, fontSize: 14 }}>
            Every model is scored out of sample: trained only on data before each date, then judged on what happened next.
            The information coefficient (IC) measures how well its ranking matched the next {model.horizon_days ?? (assetClass === "crypto" ? 7 : 21)} days' returns (0 = no skill).
          </p>
          {model.models.length > 0 && (
            <div className="table-wrap"><table>
              <thead><tr><th>Model</th><th className="r">Mean IC</th><th className="r">t-stat</th></tr></thead>
              <tbody>{model.models.map((m) => (
                <tr key={m.name}><td>{m.name}</td><td className={`r num ${tone(m.mean_ic)}`}>{m.mean_ic != null ? m.mean_ic.toFixed(3) : "—"}</td><td className="r num">{m.t_stat != null ? m.t_stat.toFixed(1) : "—"}</td></tr>
              ))}</tbody>
            </table></div>
          )}
          {open && <BacktestChart assetClass={assetClass} />}
        </div>
      </Expander>
    </div>
  );
}

function BacktestChart({ assetClass }: { assetClass: AssetClass }) {
  const bt = useLoad(() => api.get<ModelBacktest>(`/auto/${assetClass}/backtest`), [assetClass]);
  if (bt.error) return <ErrorBox error={bt.error} onRetry={bt.reload} />;
  if (!bt.data) return <Skeleton lines={4} />;
  const d = bt.data;
  if (d.curve.length < 2) return <div className="faint">{d.message ?? "No backtest yet."}</div>;
  const bench = d.benchmark ?? (assetClass === "crypto" ? "BTC" : "SPY");
  const series = [{ name: "Auto-trader", color: "#e11d2e", values: d.curve.map((c) => c.equity) }];
  if (d.curve.every((c) => c.benchmark != null)) series.push({ name: bench, color: "#a1a1aa", values: d.curve.map((c) => c.benchmark as number) });
  return (
    <div className="stack" style={{ gap: 8 }}>
      <h3 style={{ margin: 0 }}>Backtest vs {bench}</h3>
      <LineChart height={220} labels={d.curve.map((c) => c.date)} series={series} format={(v) => f.money(v, 0)} />
      <div className="faint" style={{ fontSize: 13 }}>
        Auto-trader {f.frac(d.metrics.cagr, 1, true)}/yr, worst drop {f.frac(Math.abs(d.metrics.max_drawdown ?? 0), 0)} · {bench} {f.frac(d.benchmark_metrics.cagr, 1, true)}/yr, worst drop {f.frac(Math.abs(d.benchmark_metrics.max_drawdown ?? 0), 0)}
      </div>
      {d.notes.map((n, i) => <div key={i} className="faint" style={{ fontSize: 12 }}>{n}</div>)}
    </div>
  );
}

export function useTraderActions(trader: AutoTrader, onChanged: (t?: AutoTrader) => void) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState("");
  async function act(action: "pause" | "resume" | "stop" | "rebalance") {
    if (action === "stop" && !confirm("Stop this auto-trader and sell everything it holds?")) return;
    setBusy(action);
    setError(null);
    setMessage("");
    try {
      const r = await api.post<AutoTrader>(`/auto/traders/${trader.id}/${action}`);
      if (r.message) setMessage(r.message);
      onChanged(r);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }
  return { busy, error, message, act };
}

function RunningView({ trader, onChanged }: { trader: AutoTrader; onChanged: () => void }) {
  const { busy, error, message, act } = useTraderActions(trader, onChanged);
  const [chat, setChat] = useState(false);
  const top = trader.holdings.slice(0, 6);
  const base = trader.asset_class === "crypto" ? "/app/crypto" : "/app/stocks";
  return (
    <div className="stack">
      <div className="row" style={{ gap: 8 }}>
        <StatusBadge status={trader.status} />
        {trader.status === "active" && <span className="live-dot">LIVE</span>}
        <span className="faint" style={{ fontSize: 13 }}>{trader.settings.risk_level} risk · up to {trader.settings.max_positions} holdings</span>
      </div>
      <div className="grid-metrics">
        <div className="metric"><div className="label">Value</div><div className="value num">{f.money(trader.equity)}</div><div className="sub">of {f.money(trader.started_value, 0)} started</div></div>
        <div className="metric"><div className="label">P&L</div><div className={`value num ${tone(trader.pnl)}`}>{f.smoney(trader.pnl)}</div><div className={`sub ${tone(trader.pnl_pct)}`}>{f.pct(trader.pnl_pct, 2, true)}</div></div>
        <div className="metric"><div className="label">Last rebalance</div><div className="value" style={{ fontSize: 16 }}>{f.datetime(trader.last_rebalanced_at)}</div>
          <div className="sub">{trader.next_rebalance_due ? "Next: due now" : `Next: every ${trader.settings.rebalance_days} trading days`}</div></div>
      </div>
      {top.length > 0 ? (
        <div className="table-wrap"><table>
          <thead><tr><th>Symbol</th><th className="r">Weight</th><th className="r">P&L</th></tr></thead>
          <tbody>{top.map((h) => (
            <tr key={h.symbol}><td><strong>{h.symbol}</strong></td><td className="r num">{f.frac(h.weight, 1)}</td><td className={`r num ${tone(h.pnl)}`}>{f.smoney(h.pnl)}</td></tr>
          ))}</tbody>
        </table></div>
      ) : <div className="faint" style={{ fontSize: 14 }}>No holdings yet{trader.status === "active" ? "; it buys on the next rebalance (during market hours)." : "."}</div>}
      {trader.holdings.length > top.length && <div className="faint" style={{ fontSize: 13 }}>+{trader.holdings.length - top.length} more</div>}
      <div className="row" style={{ gap: 8 }}>
        {trader.status === "active" ? <button className="btn" disabled={!!busy} onClick={() => act("pause")}>{busy === "pause" ? "Pausing…" : "Pause"}</button>
          : <button className="btn" disabled={!!busy} onClick={() => act("resume")}>{busy === "resume" ? "Resuming…" : "Resume"}</button>}
        <button className="btn ghost" disabled={!!busy} onClick={() => act("stop")}>{busy === "stop" ? "Stopping…" : "Stop"}</button>
        <button className="btn ghost" onClick={() => setChat(true)}>Talk to it</button>
        <Link className="btn ghost" to={`${base}/auto/${trader.id}`}>Open</Link>
      </div>
      {message && <div className="notice">{message}</div>}
      {error ? <ErrorBox error={errMsg(error)} /> : null}
      {chat && (
        <Drawer title={<h2 style={{ margin: 0 }}>Talk to your auto-trader</h2>} onClose={() => setChat(false)}>
          <StrategyChat targetType="auto" targetId={trader.id} onApplied={onChanged} compact />
        </Drawer>
      )}
    </div>
  );
}

function modeLabel(model: ModelPicks): string {
  switch (model.model_used) {
    case "ml_ensemble": return "Using: ML ensemble";
    case "factor_rules": return "Using: proven factor rules — ML hasn't shown skill yet";
    case "index": return `Holding ${model.index_symbol ?? "the index"} — no model has beaten it yet`;
    default: return model.running ? "Model building…" : "Model not built yet";
  }
}
