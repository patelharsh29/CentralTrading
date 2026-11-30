// One practice strategy: exactly what it does, live status, a backtest, orders, and its chat.

import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import type { AssetClass, PracticeBacktest, PracticeDetail as Detail } from "../api-types/v2";
import LineChart from "../components/LineChart";
import { legStatusText, Readback } from "../components/Practice";
import StrategyChat from "../components/StrategyChat";
import { Empty, ErrorBox, Expander, Metric, Skeleton, StatusBadge, useLoad } from "../components/ui";
import { f, tone } from "../lib/format";

export default function PracticeDetail({ assetClass }: { assetClass: AssetClass }) {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const d = useLoad(() => api.get<Detail>(`/practice/${id}`), [id]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState("");
  const [years, setYears] = useState(3);
  const [bt, setBt] = useState<PracticeBacktest | null>(null);
  const [btBusy, setBtBusy] = useState(false);
  const [btError, setBtError] = useState<unknown>(null);
  const back = `/app/${assetClass}`;

  async function act(action: "start" | "pause" | "delete") {
    if (action === "delete" && !confirm("Delete this plan? Positions it bought stay in your account.")) return;
    setBusy(action);
    setError(null);
    setMessage("");
    try {
      if (action === "delete") {
        await api.del(`/practice/${id}`);
        navigate(back);
        return;
      }
      const r = await api.post<{ message?: string }>(`/practice/${id}/${action}`);
      if (r.message) setMessage(r.message);
      await d.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  async function runBacktest(y = years) {
    setBtBusy(true);
    setBtError(null);
    try {
      setBt(await api.post<PracticeBacktest>(`/practice/${id}/backtest`, { years: y }));
    } catch (e) {
      setBtError(e);
    } finally {
      setBtBusy(false);
    }
  }

  if (d.error && !d.data) return <div className="stack page"><Link to={back}>← Back</Link><ErrorBox error={d.error} onRetry={d.reload} /></div>;
  if (!d.data) return <div className="page"><Skeleton lines={8} /></div>;
  const s = d.data;
  const backtest = bt ?? s.backtest;
  const program = s.program;

  return (
    <div className="stack page" style={{ gap: 20 }}>
      <Link to={back} className="faint">← {assetClass === "stocks" ? "Stocks" : "Crypto"}</Link>
      <div className="row spread">
        <div className="row" style={{ gap: 10 }}>
          <h1 style={{ margin: 0 }}>{s.name}</h1>
          <StatusBadge status={s.status} />
          {s.status === "active" && <span className="live-dot">LIVE</span>}
        </div>
        <div className="row" style={{ gap: 8 }}>
          {s.status === "active"
            ? <button className="btn" disabled={!!busy} onClick={() => act("pause")}>{busy === "pause" ? "Pausing…" : "Pause"}</button>
            : <button className="btn primary" disabled={!!busy} onClick={() => act("start")}>{busy === "start" ? "Starting…" : s.status === "finished" ? "Run again" : "Start"}</button>}
          <button className="btn ghost" disabled={!!busy} onClick={() => act("delete")}>Delete</button>
        </div>
      </div>
      {message && <div className="notice">{message}</div>}
      <ErrorBox error={error} />

      <div className="detail-grid">
        <div className="stack" style={{ gap: 20, minWidth: 0 }}>
          <section className="card">
            <h2>Exactly what it does</h2>
            <Readback readback={program?.readback ?? []} assumptions={program?.assumptions ?? []} unsupported={program?.unsupported ?? []} />
            <Expander title="Your original words"><p className="muted" style={{ margin: 0 }}>{s.instructions}</p></Expander>
          </section>

          <section className="card">
            <h2>Right now</h2>
            <div className="grid-metrics" style={{ marginBottom: 12 }}>
              <Metric label="Invested" value={f.money(s.totals.invested)} />
              <Metric label="Value" value={f.money(s.totals.value)} />
              <Metric label="Open P&L" value={f.smoney(s.totals.unrealized_pnl)} className={tone(s.totals.unrealized_pnl)} />
              <Metric label="Realized P&L" value={f.smoney(s.totals.realized_pnl)} className={tone(s.totals.realized_pnl)} />
            </div>
            <div className="stack" style={{ gap: 6 }}>
              {(program?.legs ?? []).map((leg) => {
                const st = s.state?.[leg.symbol] ?? { symbol: leg.symbol, status: "waiting" as const, qty: 0 };
                const live = s.legs.find((l) => l.symbol === leg.symbol);
                const line = legStatusText({ ...st, symbol: leg.symbol }, s, live?.price);
                return (
                  <div key={leg.symbol} className="row spread leg-line">
                    <strong>{leg.symbol}</strong>
                    <span className={tone(line.pct)} style={{ fontSize: 14 }}>{line.text}</span>
                  </div>
                );
              })}
            </div>
            {s.last_run_at && <div className="faint" style={{ fontSize: 12, marginTop: 8 }}>Last checked {f.datetime(s.last_run_at)}</div>}
          </section>

          <section className="card">
            <div className="row spread" style={{ marginBottom: 8 }}>
              <h2 style={{ margin: 0 }}>How it would have done</h2>
              <div className="row" style={{ gap: 8 }}>
                <label htmlFor="bt-years" className="sr-only">Years</label>
                <select id="bt-years" style={{ width: "auto" }} value={years} onChange={(e) => { const y = Number(e.target.value); setYears(y); if (backtest) runBacktest(y); }}>
                  {[1, 2, 3, 4, 5].map((y) => <option key={y} value={y}>{y} year{y > 1 ? "s" : ""}</option>)}
                </select>
                <button className="btn small" disabled={btBusy} onClick={() => runBacktest()}>{btBusy ? "Running…" : backtest ? "Re-run" : "Run backtest"}</button>
              </div>
            </div>
            <ErrorBox error={btError} />
            {!backtest && !btBusy && <Empty>See how this exact plan would have played out on past prices.</Empty>}
            {btBusy && !backtest && <Skeleton lines={5} />}
            {backtest && <BacktestView bt={backtest} />}
          </section>

          <section className="card">
            <h2>Orders</h2>
            {s.orders.length === 0 ? <Empty>No orders yet.</Empty> : (
              <div className="table-wrap"><table>
                <thead><tr><th>Time</th><th>Side</th><th>Symbol</th><th className="r">Qty</th><th className="r hide-sm">Amount</th><th>Status</th></tr></thead>
                <tbody>{s.orders.map((o) => (
                  <tr key={o.id} title={o.reason ?? ""}>
                    <td className="faint">{f.datetime(o.created_at)}</td><td className={o.side === "buy" ? "gain" : "loss"}>{o.side}</td>
                    <td>{o.symbol}</td><td className="r num">{f.qty(o.qty)}</td><td className="r num hide-sm">{f.money(o.notional)}</td><td>{o.status}</td>
                  </tr>
                ))}</tbody>
              </table></div>
            )}
          </section>
        </div>
        <div className="detail-side">
          <StrategyChat targetType="practice" targetId={s.id} onApplied={() => { setBt(null); d.reload(); }} />
        </div>
      </div>
    </div>
  );
}

function BacktestView({ bt }: { bt: PracticeBacktest }) {
  const s = bt.summary;
  const diff = s.return_pct - s.buy_hold_return_pct;
  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="grid-metrics">
        <Metric label="Return" value={f.pct(s.return_pct, 1, true)} className={tone(s.return_pct)} sub={`${f.money(s.start_value, 0)} → ${f.money(s.end_value, 0)}`} />
        <Metric label="vs buy & hold" value={`${f.pct(diff, 1, true)}`} className={tone(diff)} sub={`buy & hold ${f.pct(s.buy_hold_return_pct, 1, true)}`} />
        <Metric label="Worst drop" value={f.frac(-Math.abs(s.max_drawdown), 1)} sub={s.buy_hold_max_drawdown != null ? `buy & hold ${f.frac(-Math.abs(s.buy_hold_max_drawdown), 1)}` : undefined} />
      </div>
      {bt.curve.length > 1 && (
        <LineChart height={220} labels={bt.curve.map((c) => c.date)} format={(v) => f.money(v, 0)}
          series={[{ name: "Your plan", color: "#e11d2e", values: bt.curve.map((c) => c.equity) }, { name: "Buy & hold", color: "#a1a1aa", values: bt.curve.map((c) => c.buy_hold) }]} />
      )}
      <Expander title={`Details · ${s.trades} trade${s.trades === 1 ? "" : "s"}`}>
        {bt.trades.length > 0 && (
          <div className="table-wrap"><table>
            <thead><tr><th>Date</th><th>Side</th><th>Symbol</th><th className="r">Price</th><th>Why</th></tr></thead>
            <tbody>{bt.trades.map((t, i) => (
              <tr key={i}><td className="faint">{t.date}</td><td className={t.side === "buy" ? "gain" : "loss"}>{t.side}</td><td>{t.symbol}</td><td className="r num">{f.price(t.price)}</td><td className="faint">{t.reason}</td></tr>
            ))}</tbody>
          </table></div>
        )}
        {bt.notes.map((n, i) => <p key={i} className="faint" style={{ fontSize: 12, margin: "6px 0 0" }}>{n}</p>)}
      </Expander>
    </div>
  );
}
