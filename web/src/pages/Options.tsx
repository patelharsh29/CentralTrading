// Options: research and hands-on practice. A volatility scanner, a per-symbol
// outlook with a defined-risk trade idea, manual paper trades, positions,
// and the research results that explain why there is no options auto-trader.

import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError } from "../api";
import type { Candidate, OptionPositions, Outlook, Research, ScanResult, ScanRow, TradeResult } from "../api-types/v2";
import LineChart from "../components/LineChart";
import { Empty, ErrorBox, Expander, Metric, Skeleton, Tabs, useLoad } from "../components/ui";
import { f, tone } from "../lib/format";

type SortKey = "symbol" | "price" | "atm_iv" | "forecast_vol" | "premium";
const RESEARCH_SYMBOLS = ["SPY", "QQQ", "IWM"] as const;

const signalClass = (s: string) => (s === "options rich" ? "red" : s === "options cheap" ? "green" : "");

export default function Options() {
  const scan = useLoad(() => api.get<ScanResult>("/options/scan"), []);
  const positions = useLoad(() => api.get<OptionPositions>("/options/positions"), []);
  const [symbol, setSymbol] = useState<string | null>(null);

  if (scan.error instanceof ApiError && scan.error.status === 403) {
    return (
      <div className="stack page" style={{ gap: 20 }}>
        <h1>Options</h1>
        <HonestBanner />
        <div className="card row spread"><span>Options tools are part of the Pro and Elite plans.</span><Link className="btn primary" to="/app/plans">Upgrade</Link></div>
      </div>
    );
  }

  return (
    <div className="stack page" style={{ gap: 20 }}>
      <h1 style={{ margin: 0 }}>Options</h1>
      <HonestBanner />
      <Scanner scan={scan.data} error={scan.error} reload={scan.reload} onSelect={(s) => { setSymbol(s); setTimeout(() => document.getElementById("outlook")?.scrollIntoView({ behavior: "smooth" }), 50); }} />
      <div id="outlook">{symbol ? <OutlookCard symbol={symbol} positions={positions.data} onTraded={positions.reload} /> : (
        <section className="card"><h2>Outlook</h2><Empty>Pick a symbol in the scanner to see its volatility outlook and a defined-risk trade idea.</Empty></section>
      )}</div>
      <PositionsCard data={positions.data} error={positions.error} reload={positions.reload} />
      <ResearchCard />
    </div>
  );
}

function HonestBanner() {
  return (
    <section className="card accent">
      <div className="row spread" style={{ marginBottom: 8 }}>
        <h2 style={{ margin: 0 }}>AI options auto-trader</h2>
        <span className="badge">Coming soon</span>
      </div>
      <p className="muted" style={{ margin: "0 0 8px" }}>
        It launches only when an options strategy clears all three bars, tested on data the model never saw:
      </p>
      <ol style={{ margin: "0 0 8px", paddingLeft: 20, fontSize: 14 }}>
        <li>beats simply holding the market after trading costs,</li>
        <li>does so on SPY, QQQ and IWM, not just one of them,</li>
        <li>survives a crash like March 2020 without an outsized loss.</li>
      </ol>
      <p className="faint" style={{ margin: 0, fontSize: 13 }}>
        Until then, use the scanner, outlook and paper trades below to learn how options are priced. <a href="#research">Why it isn't live yet</a>.
      </p>
    </section>
  );
}

function Scanner({ scan, error, reload, onSelect }: { scan: ScanResult | null; error: unknown; reload: () => void; onSelect: (s: string) => void }) {
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: "premium", desc: true });
  const [q, setQ] = useState("");
  const rows = useMemo(() => {
    const needle = q.trim().toUpperCase();
    const list = (scan?.rows ?? []).filter((r) => !needle || r.symbol.includes(needle) || (r.name ?? "").toUpperCase().includes(needle));
    const val = (r: ScanRow) => r[sort.key];
    return [...list].sort((a, b) => {
      const x = val(a), y = val(b);
      if (x == null) return 1;
      if (y == null) return -1;
      const c = typeof x === "string" ? x.localeCompare(y as string) : (x as number) - (y as number);
      return sort.desc ? -c : c;
    });
  }, [scan, sort, q]);
  const th = (key: SortKey, label: string, cls = "r") => (
    <th className={cls} aria-sort={sort.key === key ? (sort.desc ? "descending" : "ascending") : "none"}>
      <button className="th-btn" onClick={() => setSort({ key, desc: sort.key === key ? !sort.desc : key !== "symbol" })}>{label}{sort.key === key ? (sort.desc ? " ↓" : " ↑") : ""}</button>
    </th>
  );
  return (
    <section className="card">
      <div className="row spread" style={{ marginBottom: 8 }}>
        <div>
          <h2 style={{ margin: 0 }}>Volatility scanner</h2>
          <div className="faint" style={{ fontSize: 13 }}>Implied vol (what options charge) vs our forecast of how much the stock will actually move.
            {scan?.data_source === "synthetic" && " Synthetic data."}</div>
        </div>
        <div style={{ flex: "1 1 180px", maxWidth: 240 }}>
          <label htmlFor="opt-q" className="sr-only">Filter</label>
          <input id="opt-q" type="search" placeholder="Filter symbols" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      </div>
      {scan?.counts && (
        <div className="row" style={{ gap: 6, marginBottom: 10 }}>
          <span className="badge red">{scan.counts["options rich"] ?? 0} rich</span>
          <span className="badge">{scan.counts["fair"] ?? 0} fair</span>
          <span className="badge green">{scan.counts["options cheap"] ?? 0} cheap</span>
        </div>
      )}
      <ErrorBox error={error} onRetry={reload} />
      {!scan && !error && <Skeleton lines={8} />}
      {scan && rows.length === 0 && <Empty>No underlyings to show.</Empty>}
      {rows.length > 0 && (
        <div className="table-wrap scroll-y"><table>
          <thead><tr>{th("symbol", "Underlying", "")}{th("price", "Price")}{th("atm_iv", "Implied")}{th("forecast_vol", "Forecast")}{th("premium", "Premium")}<th>Signal</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.symbol} className="clickable" tabIndex={0} onClick={() => onSelect(r.symbol)} onKeyDown={(e) => e.key === "Enter" && onSelect(r.symbol)}>
              <td><strong>{r.symbol}</strong>{r.name && <div className="faint ellipsis" style={{ fontSize: 12, maxWidth: 160 }}>{r.name}</div>}</td>
              <td className="r num">{f.price(r.price)}</td>
              <td className="r num">{f.frac(r.atm_iv, 1)}</td>
              <td className="r num">{f.frac(r.forecast_vol, 1)}</td>
              <td className="r num">{f.frac(r.premium, 0, true)}</td>
              <td><span className={`badge ${signalClass(r.signal)}`}>{r.signal}</span></td>
            </tr>
          ))}</tbody>
        </table></div>
      )}
      {scan?.method && <Expander title="How the scanner works"><p className="faint" style={{ fontSize: 13, margin: 0 }}>{scan.method}</p>
        {scan.notes?.map((n, i) => <p key={i} className="faint" style={{ fontSize: 13, margin: "6px 0 0" }}>{n}</p>)}</Expander>}
    </section>
  );
}

function VolGauge({ implied, forecast }: { implied: number | null; forecast: number | null }) {
  if (implied == null || forecast == null) return null;
  const max = Math.max(implied, forecast) * 1.25 || 1;
  return (
    <div className="stack" style={{ gap: 6 }} aria-label={`Implied ${f.frac(implied)} vs forecast ${f.frac(forecast)}`}>
      {[{ label: "Implied (options price)", v: implied, c: "var(--red)" }, { label: "Our forecast", v: forecast, c: "var(--muted)" }].map((b) => (
        <div key={b.label}>
          <div className="row spread" style={{ fontSize: 13 }}><span className="muted">{b.label}</span><span className="num">{f.frac(b.v, 1)}</span></div>
          <div className="bar"><span style={{ width: `${(b.v / max) * 100}%`, background: b.c }} /></div>
        </div>
      ))}
    </div>
  );
}

function OutlookCard({ symbol, positions, onTraded }: { symbol: string; positions: OptionPositions | null; onTraded: () => void }) {
  const o = useLoad(() => api.get<Outlook>(`/options/outlook?symbol=${encodeURIComponent(symbol)}`), [symbol]);
  const d = o.data?.symbol === symbol ? o.data : null;
  return (
    <section className="card">
      <div className="row spread"><h2 style={{ margin: 0 }}>{symbol} outlook</h2>{d && <span className="num">{f.price(d.price)}</span>}</div>
      <ErrorBox error={o.error} onRetry={o.reload} />
      {!d && !o.error && <Skeleton lines={6} />}
      {d && (
        <div className="stack" style={{ gap: 16, marginTop: 12 }}>
          <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))" }}>
            <div className="stack" style={{ gap: 10 }}>
              <VolGauge implied={d.volatility.atm_iv} forecast={d.volatility.forecast_vol} />
              <div className="row" style={{ gap: 6 }}>
                <span className={`badge ${signalClass(d.volatility.signal)}`}>{d.volatility.signal}</span>
                <span className="faint" style={{ fontSize: 13 }}>premium {f.frac(d.volatility.premium, 0, true)}</span>
              </div>
              {d.volatility.signal_text && <div className="muted" style={{ fontSize: 14 }}>{d.volatility.signal_text}</div>}
              {d.term_structure.text && <div className="faint" style={{ fontSize: 13 }}>{d.term_structure.text}</div>}
            </div>
            <div className="stack" style={{ gap: 8 }}>
              {d.decision ? (
                <>
                  <div className={d.decision.sell_premium ? "notice" : "notice"}>
                    <strong>{d.decision.sell_premium ? "Setup: conditions favour selling a defined-risk put spread" : "No setup: the model would not sell premium here"}</strong>
                  </div>
                  <ul className="reasons">{d.decision.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
                  <div className="faint" style={{ fontSize: 12 }}>{d.decision.rule}</div>
                </>
              ) : <div className="faint">Not enough data for a decision.</div>}
            </div>
          </div>
          {d.accuracy?.summary && <div className="faint" style={{ fontSize: 13 }}>Model accuracy ({d.accuracy.model_name}): {d.accuracy.summary}</div>}
          {d.candidate ? <CandidateTrade c={d.candidate} note={d.candidate_note} positions={positions} onTraded={onTraded} /> :
            <Empty>{d.candidate_note ?? "No trade idea for this symbol."}</Empty>}
          <div className="faint" style={{ fontSize: 13 }}>{d.research_note}</div>
        </div>
      )}
    </section>
  );
}

function tradeBlocker(p: OptionPositions | null): string | null {
  if (!p) return null;
  if (!p.connected) return p.message ?? "Connect an Alpaca account (paper is free) in Settings to trade options.";
  if (p.account && !p.account.can_trade_spreads) return `Your Alpaca account has options level ${p.account.options_level}; spreads need level 3. Request it in Alpaca's dashboard (paper accounts can enable it instantly).`;
  return null;
}

function CandidateTrade({ c, note, positions, onTraded }: { c: Candidate; note: string | null; positions: OptionPositions | null; onTraded: () => void }) {
  const [qty, setQty] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<TradeResult | null>(null);
  const blocker = tradeBlocker(positions);

  async function place() {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const r = await api.post<TradeResult>("/options/trade", { ...c.order, qty });
      setResult(r);
      onTraded();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="readback-card stack" style={{ gap: 12 }}>
      <div className="row spread"><h3 style={{ margin: 0 }}>Trade idea: {c.structure}</h3><span className="faint" style={{ fontSize: 12 }}>{c.source}</span></div>
      <div className="table-wrap"><table>
        <thead><tr><th>Leg</th><th className="r">Strike</th><th className="hide-sm">Expiry</th><th className="r">Mid</th><th className="r hide-sm">Delta</th></tr></thead>
        <tbody>{c.legs.map((l) => (
          <tr key={l.symbol}><td className={l.side === "sell" ? "loss" : "gain"}>{l.side} {l.kind === "P" ? "put" : "call"}</td><td className="r num">{l.strike}</td>
            <td className="hide-sm">{c.expiry} ({c.dte}d)</td><td className="r num">{f.price(l.mid)}</td><td className="r num hide-sm">{l.delta != null ? l.delta.toFixed(2) : "—"}</td></tr>
        ))}</tbody>
      </table></div>
      <div className="grid-metrics">
        <Metric label="Credit" value={f.money(c.max_profit, 0)} sub={`${f.money(c.credit_mid)}/share`} />
        <Metric label="Max loss" value={f.money(c.max_loss, 0)} sub="per contract" />
        <Metric label="Breakeven" value={f.price(c.breakeven)} />
        <Metric label="Chance of profit" value={f.frac(c.chance_of_profit, 0)} sub="≈ 1 − |Δ short|" />
      </div>
      {note && <div className="error" style={{ fontSize: 14 }}>{note}</div>}
      <Expander title="Details">
        <ul className="reasons">{c.explanation.map((x, i) => <li key={i}>{x}</li>)}</ul>
        <p className="faint" style={{ fontSize: 13 }}>{c.management.text}</p>
        <p className="faint" style={{ fontSize: 13, margin: 0 }}>{c.sizing.text}</p>
      </Expander>
      <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
        <label htmlFor="opt-qty" style={{ margin: 0, whiteSpace: "nowrap" }}>Contracts</label>
        <input id="opt-qty" type="number" min={1} max={100} value={qty} style={{ width: 90 }} onChange={(e) => setQty(Math.max(1, Math.min(100, Number(e.target.value) || 1)))} />
        <button className="btn primary" disabled={busy || !!blocker} onClick={place}>{busy ? "Placing…" : "Place paper trade"}</button>
      </div>
      {blocker && <div className="notice" style={{ fontSize: 14 }}>{blocker} <Link to="/app/settings">Settings</Link></div>}
      <ErrorBox error={error} />
      {result && (
        <div className={result.status === "rejected" || result.status === "error" ? "error" : "notice"}>
          {result.status === "rejected" || result.status === "error"
            ? `Not placed: ${result.reason ?? result.status}`
            : `${result.is_paper ? "Paper" : "Live"} order ${result.status}: ${result.qty} × ${result.structure}${result.risk ? ` · max loss ${f.money(result.risk.max_loss, 0)}` : ""}.`}
          {result.notes.map((n, i) => <div key={i} style={{ fontSize: 13 }}>{n}</div>)}
        </div>
      )}
    </div>
  );
}

function PositionsCard({ data, error, reload }: { data: OptionPositions | null; error: unknown; reload: () => void }) {
  return (
    <section className="card">
      <h2>Your options positions</h2>
      <ErrorBox error={error} onRetry={reload} />
      {!data && !error && <Skeleton lines={3} />}
      {data && !data.connected && <Empty>{data.message}</Empty>}
      {data?.connected && data.groups.length === 0 && <Empty>No open options positions.</Empty>}
      {data?.connected && data.groups.length > 0 && (
        <div className="table-wrap"><table>
          <thead><tr><th>Underlying</th><th>Expiry</th><th className="r">Value</th><th className="r">P&L</th></tr></thead>
          <tbody>{data.groups.map((g) => (
            <tr key={`${g.underlying}-${g.expiry}`} title={g.legs.join(", ")}>
              <td><strong>{g.underlying}</strong><div className="faint" style={{ fontSize: 12 }}>{g.legs.length} leg{g.legs.length > 1 ? "s" : ""}</div></td>
              <td>{g.expiry} <span className="faint">({g.dte}d)</span></td>
              <td className="r num">{f.money(g.market_value)}</td>
              <td className={`r num ${tone(g.unrealized_pl)}`}>{f.smoney(g.unrealized_pl)}</td>
            </tr>
          ))}</tbody>
        </table></div>
      )}
    </section>
  );
}

function ResearchCard() {
  const [sym, setSym] = useState<(typeof RESEARCH_SYMBOLS)[number]>("SPY");
  const r = useLoad(() => api.get<Research>(`/options/research?symbol=${sym}`), [sym]);
  const d = r.data?.symbol === sym ? r.data : null;
  const chart = useMemo(() => {
    if (!d?.benchmark?.curve?.length) return null;
    const dates = d.benchmark.curve.map((c) => c.date);
    const byDate = (curve?: { date: string; equity: number }[]) => {
      const m = new Map((curve ?? []).map((c) => [c.date, c.equity]));
      let last = NaN;
      return dates.map((dt) => (last = m.get(dt) ?? last));
    };
    const colors = ["#e11d2e", "#ff8a95", "#7c2d36", "#f59e0b"];
    const series = d.strategies.filter((s) => s.curve?.length).map((s, i) => ({ name: s.name, color: colors[i % colors.length], values: byDate(s.curve) }));
    series.push({ name: d.benchmark.name, color: "#a1a1aa", values: d.benchmark.curve.map((c) => c.equity) });
    return { dates, series: series.filter((s) => s.values.every(Number.isFinite)) };
  }, [d]);
  const v = d?.validation.put_index;
  return (
    <section className="card" id="research">
      <div className="row spread" style={{ marginBottom: 8 }}>
        <h2 style={{ margin: 0 }}>Research: why there's no options auto-trader</h2>
        <Tabs label="Research symbol" value={sym} options={RESEARCH_SYMBOLS} onChange={setSym} />
      </div>
      <ErrorBox error={r.error} onRetry={r.reload} />
      {!d && !r.error && <Skeleton lines={6} />}
      {d && (
        <div className="stack" style={{ gap: 12 }}>
          <ul className="reasons">{d.conclusion.map((c, i) => <li key={i}>{c}</li>)}</ul>
          {v && <div className="notice" style={{ fontSize: 14 }}>
            Validation: our simulator reproduces the {v.what} — {f.frac(v.simulated.cagr, 1)}/yr simulated vs {f.frac(v.actual.cagr, 1)}/yr actual ({v.period}), monthly-return correlation {v.monthly_return_correlation.toFixed(2)}.
          </div>}
          <div>
            <h3>Results on real data ({d.documented_results.period})</h3>
            <div className="table-wrap"><table>
              <thead><tr><th>Strategy</th><th className="r">Per year</th><th className="r">Worst drop</th><th className="r hide-sm">Sharpe</th></tr></thead>
              <tbody>{d.documented_results.strategies.map((s) => (
                <tr key={s.name} className={s.name.startsWith("Buy & hold") ? "highlight" : ""}><td>{s.name}</td><td className="r num">{f.frac(s.cagr, 1)}</td>
                  <td className="r num">{f.frac(s.max_drawdown != null ? -Math.abs(s.max_drawdown) : null, 0)}</td><td className="r num hide-sm">{s.sharpe != null ? s.sharpe.toFixed(2) : "—"}</td></tr>
              ))}</tbody>
            </table></div>
          </div>
          <Expander title={`Recomputed on current data${d.data_source === "synthetic" ? " (synthetic)" : ""}`}>
            {chart && chart.dates.length > 1 ? <LineChart height={240} labels={chart.dates} series={chart.series} format={(x) => f.money(x, 0)} /> : <div className="faint">No chart available.</div>}
            {d.notes.map((n, i) => <p key={i} className="faint" style={{ fontSize: 12, margin: "6px 0 0" }}>{n}</p>)}
          </Expander>
        </div>
      )}
    </section>
  );
}
