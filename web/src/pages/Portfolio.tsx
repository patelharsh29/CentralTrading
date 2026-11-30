// Portfolio (home after sign-in): live value and chart, what's running,
// holdings, live activity, and Cash out.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import type {
  ActivityOrder, AutoTrader, CashOutResult, HistoryRange, PortfolioHistory, PortfolioPosition, PortfolioSummary, PracticeDetail,
} from "../api-types/v2";
import LineChart from "../components/LineChart";
import QuoteDrawer, { chartLabel } from "../components/QuoteDrawer";
import { Empty, ErrorBox, Modal, Skeleton, StatusBadge, Tabs, useLoad } from "../components/ui";
import { f, tone } from "../lib/format";
import { usePortfolioStream } from "../lib/usePortfolioStream";

type ChartRange = "LIVE" | HistoryRange;
const RANGES: readonly ChartRange[] = ["LIVE", "1D", "1W", "1M", "3M", "1Y", "ALL"];
const LIVE_MAX_POINTS = 600;

interface BankLink { id: string; institution: string; mask: string }

const managerPath = (m: { type: string; id: string }, assetClass?: string | null) =>
  m.type === "auto" ? `/app/${assetClass === "crypto" ? "crypto" : "stocks"}/auto/${m.id}`
    : m.type === "practice" ? `/app/${assetClass === "crypto" ? "crypto" : "stocks"}/practice/${m.id}` : null;

export default function Portfolio() {
  const { config } = useAuth();
  const initial = useLoad(() => api.get<PortfolioSummary>("/portfolio/summary"), []);
  const [activity, setActivity] = useState<ActivityOrder[] | null>(null);
  const [fresh, setFresh] = useState<Set<string>>(new Set());
  const [range, setRange] = useState<ChartRange>("LIVE");
  const [live, setLive] = useState<{ t: string; equity: number }[]>([]);
  const [flash, setFlash] = useState<"up" | "down" | null>(null);
  const [quote, setQuote] = useState<string | null>(null);
  const [cashOut, setCashOut] = useState(false);
  const [bank, setBank] = useState<"deposit" | "withdraw" | null>(null);
  const lastEquity = useRef<number | null>(null);

  const onActivity = useCallback((o: ActivityOrder) => {
    setActivity((a) => (a?.some((x) => x.id === o.id) ? a : [o, ...(a ?? [])].slice(0, 100)));
    setFresh((s) => new Set(s).add(o.id));
    setTimeout(() => setFresh((s) => { const n = new Set(s); n.delete(o.id); return n; }), 2000);
  }, []);
  const stream = usePortfolioStream(onActivity);
  const summary = stream.tick ?? initial.data;

  useEffect(() => {
    api.get<{ orders: ActivityOrder[] }>("/portfolio/activity?limit=50").then((r) => setActivity(r.orders)).catch(() => setActivity([]));
  }, []);

  // Seed the LIVE chart with today's history, then append every tick.
  useEffect(() => {
    api.get<PortfolioHistory>("/portfolio/history?range=1D").then((h) => setLive((l) => (l.length ? l : h.points.slice(-120)))).catch(() => undefined);
  }, []);
  useEffect(() => {
    const t = stream.tick;
    if (!t) return;
    setLive((l) => [...l, { t: t.as_of, equity: t.equity }].slice(-LIVE_MAX_POINTS));
    if (lastEquity.current != null && t.equity !== lastEquity.current) {
      setFlash(t.equity > lastEquity.current ? "up" : "down");
      const timer = setTimeout(() => setFlash(null), 700);
      lastEquity.current = t.equity;
      return () => clearTimeout(timer);
    }
    lastEquity.current = t.equity;
  }, [stream.tick]);

  const history = useLoad(() => (range === "LIVE" ? Promise.resolve(null) : api.get<PortfolioHistory>(`/portfolio/history?range=${range}`)), [range]);
  const points = range === "LIVE" ? live : history.data?.points ?? [];
  const intraday = range === "LIVE" || range === "1D" || range === "1W";
  const chartUp = points.length > 1 ? points[points.length - 1].equity >= points[0].equity : true;

  if (initial.error && !summary) return <div className="page"><h1>Portfolio</h1><ErrorBox error={initial.error} onRetry={initial.reload} /></div>;

  return (
    <div className="stack page" style={{ gap: 20 }}>
      <section className="card hero-card">
        <div className="row spread">
          <div className="row" style={{ gap: 8 }}>
            <span className={`live-dot ${stream.status === "live" ? "" : "off"}`} title={stream.status}>
              {stream.status === "live" ? "LIVE" : stream.status === "paused" ? "PAUSED" : stream.status === "error" ? "OFFLINE" : "CONNECTING"}
            </span>
            {summary && <span className={`badge ${summary.is_paper ? "" : "red"}`}>{summary.is_paper ? "Paper" : "Live"}{summary.broker !== "paper" ? ` · ${summary.broker}` : ""}</span>}
            {summary && !summary.market_open && <span className="badge">Market closed</span>}
          </div>
          <div className="row" style={{ gap: 8 }}>
            {config?.flags.bank_linking && <>
              <button className="btn ghost small" onClick={() => setBank("deposit")}>Deposit</button>
              <button className="btn ghost small" onClick={() => setBank("withdraw")}>Withdraw</button>
            </>}
            <button className="btn primary" onClick={() => setCashOut(true)} disabled={!summary}>Cash out</button>
          </div>
        </div>
        {!summary ? <div style={{ marginTop: 16 }}><Skeleton lines={2} height={28} /></div> : (
          <div style={{ marginTop: 12 }}>
            <div className="faint" style={{ fontSize: 13 }}>Total value</div>
            <div className={`hero-value num ${flash ? `flash-${flash}` : ""}`}>{f.money(summary.equity)}</div>
            <div className={`num ${tone(summary.day_change)}`} style={{ fontSize: 15 }}>
              {f.smoney(summary.day_change)} ({f.pct(summary.day_change_pct, 2, true)}) today
            </div>
            <div className="faint num" style={{ fontSize: 13, marginTop: 4 }}>{f.money(summary.cash)} cash · {f.money(summary.invested)} invested</div>
          </div>
        )}
        {stream.warning && <div className="notice" style={{ marginTop: 10 }}>{stream.warning}</div>}
        <div style={{ marginTop: 16 }}>
          <Tabs label="Chart range" value={range} options={RANGES} onChange={setRange} />
          <div style={{ marginTop: 10, opacity: history.loading && range !== "LIVE" ? 0.5 : 1 }}>
            {points.length > 1 ? (
              <LineChart height={240} labels={points.map((p) => chartLabel(p.t, intraday))} format={(v) => f.money(v, 0)}
                series={[{ name: "Value", color: chartUp ? "#22c55e" : "#f87171", values: points.map((p) => p.equity) }]} />
            ) : (
              <Empty>{range === "LIVE" ? "Waiting for live ticks…" : history.loading ? "Loading…" : "No history for this range yet. Value is recorded about once a minute while the app is open."}</Empty>
            )}
          </div>
        </div>
      </section>

      {summary && <RunningNow summary={summary} />}

      <section className="card">
        <h2>Holdings</h2>
        {!summary ? <Skeleton lines={4} /> : summary.positions.length === 0 ? (
          <Empty>Nothing held yet. Start an AI auto-trader or a practice plan on the <Link to="/app/stocks">Stocks</Link> or <Link to="/app/crypto">Crypto</Link> page.</Empty>
        ) : <Holdings positions={summary.positions} onSelect={setQuote} />}
      </section>

      <section className="card">
        <h2>Activity</h2>
        {activity === null ? <Skeleton lines={4} /> : activity.length === 0 ? <Empty>No orders yet.</Empty> : (
          <ul className="activity">
            {activity.map((o) => (
              <li key={o.id} className={fresh.has(o.id) ? "slide-in" : ""}>
                <div className="row spread" style={{ gap: 8 }}>
                  <span><strong className={o.side === "buy" ? "gain" : "loss"}>{o.side.toUpperCase()}</strong> {f.qty(o.qty)} <strong>{o.symbol}</strong>
                    {o.price != null && <span className="muted"> @ {f.price(o.price)}</span>}</span>
                  <span className="faint" style={{ fontSize: 12 }}>{f.datetime(o.created_at)}</span>
                </div>
                <div className="row" style={{ gap: 6, fontSize: 12 }}>
                  <span className={`badge ${o.status === "filled" ? "green" : o.status === "rejected" || o.status === "error" ? "red" : ""}`}>{o.status}</span>
                  {o.strategy && <span className="badge">{o.strategy.name}</span>}
                  {o.cash_out && <span className="badge red">cash out</span>}
                  {o.reason && <span className="faint ellipsis" style={{ maxWidth: "100%" }}>{o.reason}</span>}
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {quote && <QuoteDrawer symbol={quote} onClose={() => setQuote(null)} />}
      {cashOut && summary && <CashOutModal summary={summary} bankEnabled={!!config?.flags.bank_linking} onClose={() => setCashOut(false)} onDone={initial.reload} />}
      {bank && <BankModal direction={bank} onClose={() => setBank(null)} defaultAmount={bank === "withdraw" ? Math.floor(summary?.cash ?? 0) : 1000} />}
    </div>
  );
}

function Holdings({ positions, onSelect }: { positions: PortfolioPosition[]; onSelect: (s: string) => void }) {
  return (
    <div className="table-wrap"><table>
      <thead><tr><th>Symbol</th><th className="r hide-sm">Qty</th><th className="r">Price</th><th className="r">Value</th><th className="r">P&L</th><th className="hide-sm">Managed by</th></tr></thead>
      <tbody>{positions.map((p) => (
        <tr key={p.symbol} className="clickable" tabIndex={0} onClick={() => onSelect(p.symbol)} onKeyDown={(e) => e.key === "Enter" && onSelect(p.symbol)}>
          <td><strong>{p.symbol}</strong></td>
          <td className="r num hide-sm">{f.qty(p.qty)}</td>
          <td className="r num">{f.price(p.price)}</td>
          <td className="r num">{f.money(p.market_value)}</td>
          <td className={`r num ${tone(p.unrealized_pl)}`}>{f.smoney(p.unrealized_pl)}<div style={{ fontSize: 12 }}>{f.pct(p.unrealized_pl_pct, 1, true)}</div></td>
          <td className="hide-sm">{p.managed_by ? <span className="chip static">{p.managed_by.name}</span> : <span className="faint">you</span>}</td>
        </tr>
      ))}</tbody>
    </table></div>
  );
}

/** One card per running auto-trader / practice plan, with value, P&L and Pause/Resume. */
function RunningNow({ summary }: { summary: PortfolioSummary }) {
  // The summary lists only *active* items; keep ones seen this visit so a card
  // the user just paused stays put (with Resume) instead of vanishing.
  const [seen, setSeen] = useState<PortfolioSummary["running"]>([]);
  useEffect(() => {
    setSeen((s) => {
      const ids = new Set(s.map((x) => x.id));
      const added = summary.running.filter((r) => !ids.has(r.id));
      return added.length ? [...s, ...added] : s;
    });
  }, [summary.running]);
  const items = seen.length ? seen : summary.running;
  const key = `${items.map((r) => r.id).join(",")}|${summary.running.map((r) => r.id).join(",")}`;
  const autos = useLoad(() => (items.some((r) => r.type === "auto") ? api.get<AutoTrader[]>("/auto") : Promise.resolve([])), [key]);
  const practiceIds = items.filter((r) => r.type === "practice").map((r) => r.id);
  const practices = useLoad(() => Promise.all(practiceIds.map((id) => api.get<PracticeDetail>(`/practice/${id}`).catch(() => null))), [key]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);

  async function toggle(type: string, id: string, active: boolean) {
    setBusy(id);
    setError(null);
    try {
      if (type === "auto") await api.post(`/auto/traders/${id}/${active ? "pause" : "resume"}`);
      else await api.post(`/practice/${id}/${active ? "pause" : "start"}`);
      await Promise.all([autos.reload(), practices.reload()]);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  const cards = useMemo(() => items.map((r) => {
    if (r.type === "auto") {
      const t = autos.data?.find((x) => x.id === r.id);
      return { ...r, status: t?.status ?? "active", value: t?.equity ?? null, pnl: t?.pnl ?? null, pnlPct: t?.pnl_pct ?? null };
    }
    if (r.type === "practice") {
      const p = practices.data?.find((x) => x?.id === r.id);
      const pnl = p ? p.totals.unrealized_pnl + p.totals.realized_pnl : null;
      return { ...r, status: p?.status ?? "active", value: p?.totals.value ?? null, pnl, pnlPct: p && p.totals.invested ? (p.totals.unrealized_pnl / p.totals.invested) * 100 : null };
    }
    return { ...r, status: "active", value: null, pnl: null, pnlPct: null };
  }), [items, autos.data, practices.data]);

  if (!cards.length) return null;
  return (
    <section className="card">
      <h2>Running now</h2>
      <ErrorBox error={error} />
      <div className="grid">
        {cards.map((c) => {
          const path = managerPath(c, c.asset_class);
          const active = c.status === "active";
          return (
            <div key={c.id} className="metric stack" style={{ gap: 8 }}>
              <div className="row spread"><strong className="ellipsis" style={{ maxWidth: "70%" }}>{c.name}</strong><StatusBadge status={c.status} /></div>
              <div className="row spread num">
                <span style={{ fontSize: 18, fontWeight: 700 }}>{f.money(c.value)}</span>
                <span className={tone(c.pnl)}>{f.smoney(c.pnl)} {c.pnlPct != null && `(${f.pct(c.pnlPct, 1, true)})`}</span>
              </div>
              <div className="row" style={{ gap: 6 }}>
                {c.type !== "strategy" && (
                  <button className="btn small" disabled={busy === c.id} onClick={() => toggle(c.type, c.id, active)}>{active ? "Pause" : "Resume"}</button>
                )}
                {path && <Link className="btn ghost small" to={path}>Open</Link>}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function CashOutModal({ summary, bankEnabled, onClose, onDone }: { summary: PortfolioSummary; bankEnabled: boolean; onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<CashOutResult | null>(null);

  async function go() {
    setBusy(true);
    setError(null);
    try {
      setResult(await api.post<CashOutResult>("/portfolio/cash-out", { confirm: true }));
      onDone();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Modal title={result ? "Cashed out" : "Cash out everything?"} onClose={onClose}>
      {!result ? (
        <div className="stack">
          <p>This stops every auto-trader and strategy and sells everything at market. You'll have about <strong className="num">{f.money(summary.equity)}</strong> in cash.</p>
          <p className="faint" style={{ fontSize: 13 }}>Market orders fill at the current price, which can differ slightly from what's shown.{!summary.market_open && " The stock market is closed, so stock sales fill when it opens."}</p>
          <ErrorBox error={error} />
          <div className="row" style={{ justifyContent: "flex-end", gap: 8 }}>
            <button className="btn ghost" onClick={onClose} disabled={busy}>Cancel</button>
            <button className="btn primary" onClick={go} disabled={busy}>{busy ? "Selling…" : "Yes, cash out"}</button>
          </div>
        </div>
      ) : (
        <div className="stack">
          <div className={result.blocked ? "error" : "notice"}>{result.message}</div>
          <div className="num">Cash now: <strong>{f.money(result.cash)}</strong> · {result.orders.length} order{result.orders.length === 1 ? "" : "s"} sent</div>
          {bankEnabled ? <WithdrawForm amount={Math.floor(result.cash)} /> : <p className="faint" style={{ fontSize: 13, margin: 0 }}>Bank withdrawals aren't available yet; your cash stays in your brokerage account.</p>}
          <div className="row" style={{ justifyContent: "flex-end" }}><button className="btn" onClick={onClose}>Done</button></div>
        </div>
      )}
    </Modal>
  );
}

function useBankLinks() {
  return useLoad(() => api.get<BankLink[]>("/banking/links"), []);
}

function WithdrawForm({ amount: initialAmount, direction = "withdraw", onDone }: { amount: number; direction?: "deposit" | "withdraw"; onDone?: () => void }) {
  const links = useBankLinks();
  const [amount, setAmount] = useState(initialAmount);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [done, setDone] = useState("");
  const link = links.data?.[0];

  async function go() {
    if (!link) return;
    setBusy(true);
    setError(null);
    try {
      await api.post("/banking/transfers", { bank_link_id: link.id, direction, amount });
      setDone(`${direction === "withdraw" ? "Withdrawal" : "Deposit"} of ${f.money(amount)} ${direction === "withdraw" ? "to" : "from"} ${link.institution} ••••${link.mask} started.`);
      onDone?.();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  if (links.loading && !links.data) return <Skeleton lines={1} />;
  if (!link) return <div className="notice">No bank linked yet. <Link to="/app/settings">Link a bank in Settings</Link>.</div>;
  if (done) return <div className="notice">{done}</div>;
  return (
    <div className="stack" style={{ gap: 8 }}>
      <label htmlFor={`bank-amt-${direction}`}>{direction === "withdraw" ? "Withdraw to" : "Deposit from"} {link.institution} ••••{link.mask}</label>
      <div className="row" style={{ flexWrap: "nowrap" }}>
        <input id={`bank-amt-${direction}`} type="number" min={1} value={amount} onChange={(e) => setAmount(Number(e.target.value))} />
        <button className="btn primary" disabled={busy || !(amount > 0)} onClick={go}>{busy ? "Sending…" : direction === "withdraw" ? "Withdraw to bank" : "Deposit"}</button>
      </div>
      <ErrorBox error={error} />
    </div>
  );
}

function BankModal({ direction, onClose, defaultAmount }: { direction: "deposit" | "withdraw"; onClose: () => void; defaultAmount: number }) {
  return (
    <Modal title={direction === "deposit" ? "Deposit" : "Withdraw"} onClose={onClose}>
      <WithdrawForm amount={defaultAmount || 1000} direction={direction} />
    </Modal>
  );
}
