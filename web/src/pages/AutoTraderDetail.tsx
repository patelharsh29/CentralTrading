// One AI auto-trader: value and P&L, holdings with weights and reasons, settings, actions, and its chat.

import { useEffect, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api";
import type { AssetClass, AutoTrader, AutoTraderSettings, RiskLevel } from "../api-types/v2";
import { DriverChips } from "../components/AiPicks";
import { useTraderActions } from "../components/AutoTraderCard";
import StrategyChat from "../components/StrategyChat";
import { Empty, ErrorBox, Expander, Metric, Skeleton, StatusBadge, useLoad } from "../components/ui";
import { f, tone } from "../lib/format";

export default function AutoTraderDetail({ assetClass }: { assetClass: AssetClass }) {
  const { id = "" } = useParams();
  const t = useLoad(() => api.get<AutoTrader>(`/auto/traders/${id}`), [id]);
  const back = `/app/${assetClass}`;

  // Keep values moving while the page is open (prices change; the trader may rebalance).
  const reload = t.reload;
  useEffect(() => {
    const timer = setInterval(() => { if (!document.hidden) reload(); }, 30_000);
    return () => clearInterval(timer);
  }, [reload]);

  if (t.error && !t.data) return <div className="stack page"><Link to={back}>← Back</Link><ErrorBox error={t.error} onRetry={t.reload} /></div>;
  if (!t.data) return <div className="page"><Skeleton lines={8} /></div>;
  return <Loaded trader={t.data} back={back} reload={t.reload} />;
}

function Loaded({ trader, back, reload }: { trader: AutoTrader; back: string; reload: () => void }) {
  const { busy, error, message, act } = useTraderActions(trader, () => reload());
  const stopped = trader.status === "stopped";
  return (
    <div className="stack page" style={{ gap: 20 }}>
      <Link to={back} className="faint">← {trader.asset_class === "stocks" ? "Stocks" : "Crypto"}</Link>
      <div className="row spread">
        <div className="row" style={{ gap: 10 }}>
          <h1 style={{ margin: 0 }}>AI {trader.asset_class} auto-trader</h1>
          <StatusBadge status={trader.status} />
          {trader.status === "active" && <span className="live-dot">LIVE</span>}
        </div>
        {!stopped && (
          <div className="row" style={{ gap: 8 }}>
            {trader.status === "active"
              ? <button className="btn" disabled={!!busy} onClick={() => act("pause")}>{busy === "pause" ? "Pausing…" : "Pause"}</button>
              : <button className="btn" disabled={!!busy} onClick={() => act("resume")}>{busy === "resume" ? "Resuming…" : "Resume"}</button>}
            <button className="btn ghost" disabled={!!busy || trader.status !== "active"} onClick={() => act("rebalance")}>{busy === "rebalance" ? "Rebalancing…" : "Rebalance now"}</button>
            <button className="btn ghost" disabled={!!busy} onClick={() => act("stop")}>{busy === "stop" ? "Stopping…" : "Stop & sell"}</button>
          </div>
        )}
      </div>
      {message && <div className="notice">{message}</div>}
      <ErrorBox error={error} />

      <div className="detail-grid">
        <div className="stack" style={{ gap: 20, minWidth: 0 }}>
          <div className="grid-metrics">
            <Metric label="Value" value={f.money(trader.equity)} sub={`${f.money(trader.value)} invested · ${f.money(trader.cash)} cash`} />
            <Metric label="P&L" value={f.smoney(trader.pnl)} className={tone(trader.pnl)} sub={<span className={tone(trader.pnl_pct)}>{f.pct(trader.pnl_pct, 2, true)}</span>} />
            <Metric label="Started with" value={f.money(trader.started_value, 0)} sub={`since ${f.date(trader.created_at)}`} />
            <Metric label="Last rebalance" value={<span style={{ fontSize: 16 }}>{f.datetime(trader.last_rebalanced_at)}</span>} sub={trader.next_rebalance_due ? "next: due now" : `every ${trader.settings.rebalance_days} trading days`} />
          </div>

          <section className="card">
            <h2>Holdings</h2>
            {trader.holdings.length === 0 ? <Empty>No holdings right now.</Empty> : (
              <div className="table-wrap"><table>
                <thead><tr><th>Symbol</th><th className="r">Weight</th><th className="r hide-sm">Qty</th><th className="r">Value</th><th className="r">P&L</th><th className="hide-sm">Why it's held</th></tr></thead>
                <tbody>{trader.holdings.map((h) => (
                  <tr key={h.symbol}>
                    <td><strong>{h.symbol}</strong>{h.rank != null && <div className="faint" style={{ fontSize: 12 }}>AI rank #{h.rank}</div>}</td>
                    <td className="r num">{f.frac(h.weight, 1)}</td>
                    <td className="r num hide-sm">{f.qty(h.qty)}</td>
                    <td className="r num">{f.money(h.value)}</td>
                    <td className={`r num ${tone(h.pnl)}`}>{f.smoney(h.pnl)}</td>
                    <td className="hide-sm"><DriverChips drivers={h.drivers} max={2} /></td>
                  </tr>
                ))}</tbody>
              </table></div>
            )}
          </section>

          {!stopped && <SettingsEditor trader={trader} onSaved={reload} />}

          <section className="card">
            <h2>Orders</h2>
            {!trader.orders?.length ? <Empty>No orders yet.</Empty> : (
              <div className="table-wrap"><table>
                <thead><tr><th>Time</th><th>Side</th><th>Symbol</th><th className="r">Amount</th><th>Status</th></tr></thead>
                <tbody>{trader.orders.map((o) => (
                  <tr key={o.id} title={o.reason ?? ""}>
                    <td className="faint">{f.datetime(o.created_at)}</td><td className={o.side === "buy" ? "gain" : "loss"}>{o.side}</td>
                    <td>{o.symbol}</td><td className="r num">{f.money(o.notional)}</td><td>{o.status}</td>
                  </tr>
                ))}</tbody>
              </table></div>
            )}
          </section>
        </div>
        <div className="detail-side">
          <StrategyChat targetType="auto" targetId={trader.id} onApplied={reload} />
        </div>
      </div>
    </div>
  );
}

function SettingsEditor({ trader, onSaved }: { trader: AutoTrader; onSaved: () => void }) {
  const [s, setS] = useState<AutoTraderSettings>(trader.settings);
  const [exclude, setExclude] = useState(trader.settings.exclude.join(", "));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saved, setSaved] = useState(false);
  useEffect(() => { setS(trader.settings); setExclude(trader.settings.exclude.join(", ")); }, [trader.settings]);

  async function save(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setSaved(false);
    try {
      await api.patch(`/auto/traders/${trader.id}`, { settings: { ...s, exclude: exclude.split(/[,\s]+/).filter(Boolean) } });
      setSaved(true);
      onSaved();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card">
      <h2>Settings</h2>
      <form onSubmit={save}>
        <div className="start-form">
          <div className="field"><label htmlFor="set-alloc">Amount ($)</label>
            <input id="set-alloc" type="number" min={1} value={s.allocation} onChange={(e) => setS({ ...s, allocation: Number(e.target.value) })} /></div>
          <div className="field"><label htmlFor="set-risk">Risk</label>
            <select id="set-risk" value={s.risk_level} onChange={(e) => setS({ ...s, risk_level: e.target.value as RiskLevel })}>
              <option value="conservative">Conservative</option><option value="moderate">Moderate</option><option value="aggressive">Aggressive</option>
            </select></div>
          <div className="field"><label htmlFor="set-max">Max holdings: {s.max_positions}</label>
            <input id="set-max" type="range" min={5} max={30} value={s.max_positions} onChange={(e) => setS({ ...s, max_positions: Number(e.target.value) })} /></div>
          <div className="field"><label htmlFor="set-ex">Exclude symbols</label>
            <input id="set-ex" value={exclude} onChange={(e) => setExclude(e.target.value.toUpperCase())} /></div>
        </div>
        <Expander title="Advanced">
          <div className="start-form">
            <div className="field"><label htmlFor="set-cap">Max weight of one holding: {Math.round(s.max_position_pct * 100)}%</label>
              <input id="set-cap" type="range" min={2} max={50} value={Math.round(s.max_position_pct * 100)} onChange={(e) => setS({ ...s, max_position_pct: Number(e.target.value) / 100 })} /></div>
            <div className="field"><label htmlFor="set-reb">Rebalance every (trading days)</label>
              <input id="set-reb" type="number" min={1} max={30} value={s.rebalance_days} onChange={(e) => setS({ ...s, rebalance_days: Number(e.target.value) })} /></div>
          </div>
          <div className="faint" style={{ fontSize: 13 }}>Target portfolio volatility at this risk level: {f.frac(trader.vol_target, 0)} a year.</div>
        </Expander>
        <div className="row" style={{ marginTop: 12 }}>
          <button className="btn primary" disabled={busy}>{busy ? "Saving…" : "Save settings"}</button>
          {saved && <span className="faint">Saved. Applies from the next rebalance.</span>}
        </div>
      </form>
      <ErrorBox error={error} />
    </section>
  );
}
