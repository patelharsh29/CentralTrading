import { useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, fmt } from "../api";
import { useAuth } from "../auth";
import LineChart from "../components/LineChart";
import PredictionsPanel from "../components/PredictionsPanel";
import type { AccountSummary, MarketSnapshot, Order, Strategy } from "../types";

const EXAMPLES = [
  "Moderate trend following on big tech that steps aside when news turns negative",
  "Conservative monthly momentum across SPY, QQQ and IWM",
  "Aggressive bitcoin and ethereum breakout strategy",
  "Buy short-term dips in large-cap consumer stocks",
];

export default function Trading() {
  const { config } = useAuth();
  const navigate = useNavigate();
  const [strategies, setStrategies] = useState<Strategy[]>([]);
  const [account, setAccount] = useState<AccountSummary | null>(null);
  const [orders, setOrders] = useState<Order[]>([]);
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [symbol, setSymbol] = useState("NVDA");
  const [market, setMarket] = useState<MarketSnapshot | null>(null);
  const [predictSymbols, setPredictSymbols] = useState<string[]>(["AAPL", "MSFT", "NVDA"]);

  useEffect(() => {
    api.get<Strategy[]>("/trading/strategies").then(setStrategies);
    api.get<AccountSummary>("/trading/account").then(setAccount).catch((e) => setError((e as Error).message));
    api.get<Order[]>("/trading/orders").then(setOrders);
  }, []);

  async function create(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const s = await api.post<Strategy>("/trading/strategies", { prompt });
      navigate(`/app/trading/${s.id}`);
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  async function lookup(e?: FormEvent) {
    e?.preventDefault();
    try {
      setMarket(await api.get<MarketSnapshot>(`/trading/market?symbol=${encodeURIComponent(symbol)}`));
    } catch (err) {
      setError((err as Error).message);
    }
  }

  return (
    <div className="stack" style={{ gap: 20 }}>
      <div className="row spread">
        <h1 style={{ margin: 0 }}>Trading</h1>
        {account && <span className={`badge ${account.is_paper ? "" : "red"}`}>{account.is_paper ? "Paper account" : "LIVE account"} · {account.broker}</span>}
      </div>
      {config?.flags.trading_kill_switch && <div className="error">Trading is paused platform-wide (kill switch on). No new orders will be placed.</div>}
      {error && <div className="error">{error}</div>}

      <form className="card" onSubmit={create}>
        <h2>Describe a strategy</h2>
        <textarea rows={3} placeholder="e.g. Trade the big AI chip stocks on multi-week trends, cut risk when the news turns bad" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        <div className="row spread" style={{ marginTop: 12 }}>
          <div className="row" style={{ gap: 6 }}>
            {EXAMPLES.map((x) => <button type="button" key={x} className="btn ghost small" onClick={() => setPrompt(x)}>{x.split(" ").slice(0, 4).join(" ")}…</button>)}
          </div>
          <button className="btn primary" disabled={busy || prompt.trim().length < 3}>{busy ? "Building…" : "Build strategy"}</button>
        </div>
      </form>

      {account && (
        <div className="grid-metrics">
          <div className="metric"><div className="label">Equity</div><div className="value">{fmt.money(account.account.equity)}</div></div>
          <div className="metric"><div className="label">Cash</div><div className="value">{fmt.money(account.account.cash)}</div></div>
          <div className="metric"><div className="label">Positions</div><div className="value">{account.positions.length}</div></div>
          <div className="metric"><div className="label">Strategies</div><div className="value">{strategies.length}</div></div>
        </div>
      )}

      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 3fr) minmax(0, 2fr)" }}>
        <div className="card">
          <h2>Your strategies</h2>
          {strategies.length === 0 && <p className="muted">No strategies yet. Describe one above.</p>}
          <div className="stack">
            {strategies.map((s) => (
              <Link key={s.id} to={`/app/trading/${s.id}`} className="card" style={{ padding: 14, color: "var(--text)", textDecoration: "none" }}>
                <div className="row spread">
                  <strong>{s.name}</strong>
                  <span className={`badge ${s.status === "active" ? "green" : ""}`}>{s.status}</span>
                </div>
                <div className="muted" style={{ fontSize: 13 }}>{s.spec.symbols.join(", ")} · {s.spec.style.replace("_", " ")} · {s.spec.risk_level}</div>
              </Link>
            ))}
          </div>
        </div>
        <div className="card">
          <h2>Positions</h2>
          {!account?.positions.length ? <p className="muted">No open positions.</p> : (
            <div className="table-wrap"><table>
              <thead><tr><th>Symbol</th><th>Qty</th><th>Value</th><th>P/L</th></tr></thead>
              <tbody>{account.positions.map((p) => (
                <tr key={p.symbol}><td>{p.symbol}</td><td>{p.qty.toFixed(4)}</td><td>{fmt.money(p.market_value)}</td>
                  <td className={p.unrealized_pl >= 0 ? "gain" : "loss"}>{fmt.money(p.unrealized_pl)}</td></tr>
              ))}</tbody>
            </table></div>
          )}
        </div>
      </div>

      <PredictionsPanel symbols={predictSymbols} editable onChange={setPredictSymbols} />

      <div className="card">
        <form className="row spread" onSubmit={lookup}>
          <h2 style={{ margin: 0 }}>Market lookup</h2>
          <div className="row"><input style={{ width: 160 }} value={symbol} onChange={(e) => setSymbol(e.target.value.toUpperCase())} /><button className="btn">Look up</button></div>
        </form>
        {market && (
          <div className="stack" style={{ marginTop: 14 }}>
            <div className="row"><strong style={{ fontSize: 22 }}>{market.symbol} {fmt.money(market.last)}</strong>
              {market.sentiment && <span className={`badge ${market.sentiment.sentiment >= 0 ? "green" : "red"}`}>News sentiment {market.sentiment.sentiment >= 0 ? "+" : ""}{market.sentiment.sentiment.toFixed(2)} ({market.sentiment.articles} articles)</span>}</div>
            <LineChart labels={market.history.map((h) => h.date)} series={[{ name: market.symbol, color: "#e11d2e", values: market.history.map((h) => h.close) }]} height={220} format={(v) => v.toFixed(2)} />
            {market.sentiment?.headlines.map((h) => (
              <div key={h.url} className="row spread" style={{ fontSize: 14 }}>
                <a href={h.url} target="_blank" rel="noreferrer">{h.title}</a>
                <span className="faint">{h.published_at.slice(0, 10)} · {h.event} · <span className={(h.sentiment ?? 0) >= 0 ? "gain" : "loss"}>{h.sentiment?.toFixed(2)}</span></span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <h2>Recent orders</h2>
        {orders.length === 0 ? <p className="muted">No orders yet. Activate a strategy or rebalance one to trade.</p> : (
          <div className="table-wrap"><table>
            <thead><tr><th>Time</th><th>Side</th><th>Symbol</th><th>Qty</th><th>Notional</th><th>Status</th></tr></thead>
            <tbody>{orders.map((o) => (
              <tr key={o.id}><td className="faint">{new Date(o.created_at).toLocaleString()}</td><td className={o.side === "buy" ? "gain" : "loss"}>{o.side}</td>
                <td>{o.symbol}</td><td>{o.qty.toFixed(4)}</td><td>{fmt.money(o.notional)}</td><td title={o.reason ?? ""}>{o.status}{o.reason ? " ⓘ" : ""}</td></tr>
            ))}</tbody>
          </table></div>
        )}
      </div>
    </div>
  );
}
