import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, fmt } from "../api";
import LineChart from "../components/LineChart";
import PredictionsPanel from "../components/PredictionsPanel";
import type { Backtest, Metrics, Order, Strategy } from "../types";

function MetricCard({ label, value, bench, good }: { label: string; value: string; bench?: string; good?: boolean }) {
  return (
    <div className="metric">
      <div className="label">{label}</div>
      <div className={`value ${good === undefined ? "" : good ? "gain" : "loss"}`}>{value}</div>
      {bench && <div className="sub">Buy & hold: {bench}</div>}
    </div>
  );
}

function MetricsGrid({ m, b, bt }: { m: Metrics; b: Metrics; bt: Backtest }) {
  return (
    <div className="grid-metrics">
      <MetricCard label="CAGR" value={fmt.pct(m.cagr)} bench={fmt.pct(b.cagr)} good={m.cagr >= 0} />
      <MetricCard label="Sharpe" value={fmt.num(m.sharpe)} bench={fmt.num(b.sharpe)} />
      <MetricCard label="Max drawdown" value={fmt.pct(m.max_drawdown)} bench={fmt.pct(b.max_drawdown)} />
      <MetricCard label="Volatility" value={fmt.pct(m.ann_vol)} bench={fmt.pct(b.ann_vol)} />
      <MetricCard label="Sortino" value={fmt.num(m.sortino)} />
      <MetricCard label="Win rate" value={fmt.pct(m.win_rate, 0)} />
      <MetricCard label="Trades" value={String(m.num_trades)} />
      <MetricCard label="Chance it beats cash" value={fmt.pct(m.psr, 0)} />
      {bt.relative && <MetricCard label="Chance it beats buy & hold" value={fmt.pct(bt.relative.psr_vs_benchmark, 0)} good={bt.relative.psr_vs_benchmark >= 0.5} />}
      <MetricCard label={`Chance it's real skill (${bt.trials} run${bt.trials > 1 ? "s" : ""})`} value={fmt.pct(bt.deflated_sharpe, 0)} />
      {m.avg_invested !== undefined && <MetricCard label="Average invested" value={fmt.pct(m.avg_invested, 0)} bench="100%" />}
      <MetricCard label="Costs paid" value={fmt.money(bt.total_costs)} />
    </div>
  );
}

export default function StrategyDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [strategy, setStrategy] = useState<Strategy | null>(null);
  const [bt, setBt] = useState<Backtest | null>(null);
  const [years, setYears] = useState(3);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [orders, setOrders] = useState<Order[] | null>(null);

  useEffect(() => {
    api.get<Strategy>(`/trading/strategies/${id}`).then(setStrategy).catch((e) => setError((e as Error).message));
    api.get<{ id: string }[]>(`/trading/strategies/${id}/backtests`).then((runs) => {
      if (runs[0]) api.get<Backtest>(`/trading/backtests/${runs[0].id}`).then(setBt);
    });
  }, [id]);

  async function run<T>(label: string, fn: () => Promise<T>): Promise<T | undefined> {
    setBusy(label);
    setError("");
    try {
      return await fn();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }

  if (!strategy) return <div className="muted">{error || "Loading…"}</div>;
  const s = strategy.spec;
  const curve = bt?.equity_curve ?? [];

  return (
    <div className="stack" style={{ gap: 20 }}>
      <div className="row spread">
        <div>
          <h1 style={{ marginBottom: 4 }}>{strategy.name}</h1>
          <div className="muted">“{strategy.prompt}”</div>
        </div>
        <div className="row">
          <span className={`badge ${strategy.status === "active" ? "green" : ""}`}>{strategy.status}</span>
          <button className="btn ghost small" onClick={() => run("delete", async () => { await api.del(`/trading/strategies/${id}`); navigate("/app/trading"); })}>Delete</button>
        </div>
      </div>
      {error && <div className="error">{error}</div>}

      <div className="card">
        <p>{s.summary}</p>
        <div className="row" style={{ gap: 6 }}>
          {s.symbols.map((x) => <span key={x} className="badge red">{x}</span>)}
          <span className="badge">{s.style.replace("_", " ")}</span><span className="badge">{s.risk_level}</span>
          <span className="badge">{s.horizon}</span>{s.use_sentiment && <span className="badge">news sentiment</span>}
          {s.use_ml && <span className="badge">ML signal</span>}{s.allow_short && <span className="badge">shorts allowed</span>}
          <span className="badge">kill switch at -{s.max_drawdown_pct}%</span>{s.stop_loss_atr > 0 && <span className="badge">{s.stop_loss_atr}×ATR stop</span>}
        </div>
      </div>

      <div className="card row spread">
        <div className="row">
          <label style={{ margin: 0 }}>History</label>
          <select style={{ width: 110 }} value={years} onChange={(e) => setYears(Number(e.target.value))}>
            {[1, 2, 3, 5, 8].map((y) => <option key={y} value={y}>{y} year{y > 1 ? "s" : ""}</option>)}
          </select>
          <button className="btn primary" disabled={!!busy} onClick={() => run("backtest", () => api.post<Backtest>(`/trading/strategies/${id}/backtest`, { years }).then((r) => { setBt(r); setStrategy({ ...strategy, backtest_count: r.trials }); }))}>
            {busy === "backtest" ? "Running backtest…" : "Run backtest"}
          </button>
        </div>
        <div className="row">
          <button className="btn" disabled={!!busy} onClick={() => run("rebalance", () => api.post<{ orders: Order[] }>(`/trading/strategies/${id}/rebalance`).then((r) => setOrders(r.orders)))}>
            {busy === "rebalance" ? "Rebalancing…" : "Rebalance now"}
          </button>
          <button className={`btn ${strategy.status === "active" ? "ghost" : "primary"}`} disabled={!!busy}
            onClick={() => run("status", () => api.post<Strategy>(`/trading/strategies/${id}/status`, { status: strategy.status === "active" ? "paused" : "active" }).then(setStrategy))}>
            {strategy.status === "active" ? "Pause auto-trading" : "Activate auto-trading"}
          </button>
        </div>
      </div>

      <PredictionsPanel symbols={s.symbols} usesPredictions={s.use_ml} />

      {orders && (
        <div className="card">
          <h2>Rebalance result</h2>
          {orders.length === 0 ? <p className="muted">No trades needed: holdings already match the strategy's targets.</p> : (
            <table><thead><tr><th>Side</th><th>Symbol</th><th>Qty</th><th>Notional</th><th>Status</th><th>Reason</th></tr></thead>
              <tbody>{orders.map((o) => <tr key={o.id}><td className={o.side === "buy" ? "gain" : "loss"}>{o.side}</td><td>{o.symbol}</td><td>{o.qty.toFixed(4)}</td><td>{fmt.money(o.notional)}</td><td>{o.status}</td><td className="muted">{o.reason}</td></tr>)}</tbody>
            </table>
          )}
        </div>
      )}

      {bt && (
        <>
          <div className="card stack">
            <div className="row spread">
              <h2 style={{ margin: 0 }}>Backtest {bt.period.start} → {bt.period.end}</h2>
              <span className="faint" style={{ fontSize: 13 }}>Rules: {bt.rules.join(", ")}</span>
            </div>
            <LineChart labels={curve.map((p) => p.date)} format={(v) => `$${(v / 1000).toFixed(0)}k`}
              series={[{ name: "Strategy", color: "#e11d2e", values: curve.map((p) => p.equity) },
                { name: "Buy & hold", color: "#71717a", values: curve.map((p) => p.benchmark) }]} />
            <MetricsGrid m={bt.metrics} b={bt.benchmark} bt={bt} />
            {bt.prediction_gate && (
              <div className="notice">
                AI predictions voted on {fmt.pct(bt.prediction_gate.share_open, 0)} of days. They only vote once their past calls
                show real skill (AUC ≥ 0.52); latest AUC {bt.prediction_gate.auc?.toFixed(3) ?? "n/a"} over {bt.prediction_gate.calls} calls.
              </div>
            )}
            {(bt.kill_switch_trips ?? 0) > 0 && (
              <div className="notice">
                The kill switch tripped {bt.kill_switch_trips} time{bt.kill_switch_trips === 1 ? "" : "s"}: the strategy went to cash,
                paused about a month, then resumed. In live trading it stays paused until you re-activate it.
              </div>
            )}
            <p className="faint" style={{ fontSize: 13, margin: 0 }}>
              Fills at the next day's open with slippage and market impact. Deflated Sharpe estimates the chance that
              the result reflects real skill after accounting for how many times you've re-run this strategy.
              Hypothetical results; not a guarantee of future returns.
            </p>
          </div>
          <div className="card">
            <h2>Drawdown</h2>
            <LineChart labels={curve.map((p) => p.date)} height={160} format={(v) => fmt.pct(Math.max(0, -v), 0)}
              series={[{ name: "Drawdown", color: "#f87171", values: curve.map((p) => -p.drawdown) }]} />
          </div>
          <div className="card">
            <h2>Recent trades</h2>
            <div className="table-wrap"><table>
              <thead><tr><th>Symbol</th><th>Entry</th><th>Exit</th><th>P/L</th><th>Return</th></tr></thead>
              <tbody>{bt.trades.slice(-25).reverse().map((t, i) => (
                <tr key={i}><td>{t.symbol}</td><td>{t.entry_date}</td><td>{t.open ? <span className="badge">open</span> : t.exit_date}</td>
                  <td className={t.pnl >= 0 ? "gain" : "loss"}>{fmt.money(t.pnl)}</td><td className={t.return >= 0 ? "gain" : "loss"}>{fmt.pct(t.return)}</td></tr>
              ))}</tbody>
            </table></div>
          </div>
        </>
      )}
    </div>
  );
}
