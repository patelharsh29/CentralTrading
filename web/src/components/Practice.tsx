// Practice strategies: the user's own plan in plain words, compiled to exact
// rules, read back for confirmation, then created (and run exactly).

import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import type { AssetClass, CompileResult, LegState, PracticeStrategy } from "../api-types/v2";
import { f, tone } from "../lib/format";
import { Empty, ErrorBox, Skeleton, StatusBadge } from "./ui";

const EXAMPLES: Record<AssetClass, string[]> = {
  stocks: [
    "Buy $5,000 of AAPL, keep it, and sell when it peaks",
    "Buy $2,000 of NVDA if it drops to $100, stop loss 8%",
    "Put $1,000 in MSFT and take profit at 20%",
  ],
  crypto: [
    "Buy $1,000 of BTC/USD and sell when it peaks",
    "Buy $500 of ETH/USD when RSI is below 30, trailing stop 10%",
    "Put $2,000 in SOL/USD and take profit at 25%",
  ],
};

/** "Waiting for AAPL ≤ $180" / "Holding 12.5 sh since Nov 3 · +4.2%" / "Sold Nov 20 at peak · +11.8%" */
export function legStatusText(st: LegState, strategy: PracticeStrategy, price?: number | null): { text: string; pct: number | null } {
  if (st.status === "holding") {
    const p = price ?? st.last_price;
    const pct = p && st.entry_price ? (p / st.entry_price - 1) * 100 : null;
    const unit = strategy.asset_class === "crypto" ? "" : " sh";
    return { text: `Holding ${f.qty(st.qty)}${unit} since ${f.date(st.entry_date)}${pct != null ? ` · ${f.pct(pct, 1, true)}` : ""}`, pct };
  }
  if (st.status === "sold") {
    const pct = st.exit_price && st.entry_price ? (st.exit_price / st.entry_price - 1) * 100 : null;
    return { text: `Sold ${f.date(st.exit_date)}${st.exit_reason ? ` (${st.exit_reason})` : ""}${pct != null ? ` · ${f.pct(pct, 1, true)}` : ""}`, pct };
  }
  const leg = strategy.program?.legs?.find((l) => l.symbol === st.symbol);
  const trig = leg?.entry?.[0];
  let cond = "";
  if (trig?.type === "price_at_or_below" && trig.value != null) cond = ` ≤ ${f.price(trig.value)}`;
  else if (trig?.type === "price_at_or_above" && trig.value != null) cond = ` ≥ ${f.price(trig.value)}`;
  else if (trig && trig.type !== "now") cond = ` (${trig.type.replace(/_/g, " ")}${trig.value != null ? ` ${trig.value}` : ""})`;
  return { text: `Waiting for ${st.symbol}${cond}${st.last_error ? ` · ${st.last_error}` : ""}`, pct: null };
}

/** Per-leg status lines, including legs that haven't run yet (no state). */
export function legLines(s: PracticeStrategy) {
  return (s.program?.legs ?? []).map((leg) => {
    const st: LegState = s.state?.[leg.symbol] ?? { symbol: leg.symbol, status: "waiting", qty: 0 };
    return { symbol: leg.symbol, ...legStatusText({ ...st, symbol: leg.symbol }, s) };
  });
}

export function Readback({ readback, assumptions, unsupported }: { readback: string[]; assumptions: string[]; unsupported: string[] }) {
  return (
    <div className="stack" style={{ gap: 8 }}>
      <ol className="readback">{readback.map((l, i) => <li key={i}>{l}</li>)}</ol>
      {assumptions.length > 0 && (
        <div className="faint" style={{ fontSize: 13 }}><strong>Assumptions:</strong> {assumptions.join(" ")}</div>
      )}
      {unsupported.length > 0 && (
        <div className="error" style={{ fontSize: 14 }}>
          <strong>Can't do exactly (left out):</strong>
          <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{unsupported.map((u, i) => <li key={i}>{u}</li>)}</ul>
        </div>
      )}
    </div>
  );
}

interface Props {
  assetClass: AssetClass;
  /** Text pushed in from elsewhere ("Practice with SYMBOL"); bump `prefillKey` to re-apply. */
  prefill?: string;
  prefillKey?: number;
}

export default function PracticeSection({ assetClass, prefill, prefillKey }: Props) {
  const navigate = useNavigate();
  const [text, setText] = useState("");
  const [compiled, setCompiled] = useState<CompileResult | null>(null);
  const [busy, setBusy] = useState<"compile" | "create" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [list, setList] = useState<PracticeStrategy[] | null>(null);
  const [listError, setListError] = useState<unknown>(null);
  const boxRef = useRef<HTMLTextAreaElement>(null);
  const sectionRef = useRef<HTMLElement>(null);

  const load = () => api.get<PracticeStrategy[]>(`/practice?asset_class=${assetClass}`).then((l) => { setList(l); setListError(null); }).catch(setListError);
  useEffect(() => { setList(null); load(); }, [assetClass]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!prefill) return;
    setText(prefill);
    setCompiled(null);
    sectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    setTimeout(() => boxRef.current?.focus(), 300);
  }, [prefill, prefillKey]);

  async function preview(e: FormEvent) {
    e.preventDefault();
    setBusy("compile");
    setError(null);
    try {
      setCompiled(await api.post<CompileResult>("/practice/compile", { instructions: text, asset_class: assetClass }));
    } catch (err) {
      setError(err);
    } finally {
      setBusy(null);
    }
  }

  async function create() {
    if (!compiled) return;
    setBusy("create");
    setError(null);
    try {
      const s = await api.post<PracticeStrategy>("/practice", { instructions: text, asset_class: assetClass, program: compiled.program });
      navigate(`/app/${assetClass}/practice/${s.id}`);
    } catch (err) {
      setError(err);
      setBusy(null);
    }
  }

  return (
    <section className="card" ref={sectionRef}>
      <h2>Practice strategies</h2>
      <p className="muted" style={{ fontSize: 14 }}>Your own plan, followed exactly. Describe it in plain words; you'll see the exact rules before anything runs.</p>
      {!compiled ? (
        <form onSubmit={preview}>
          <label htmlFor={`practice-${assetClass}`}>Tell the AI exactly what to do</label>
          <textarea id={`practice-${assetClass}`} ref={boxRef} rows={3} className="big-input" value={text} onChange={(e) => setText(e.target.value)} maxLength={4000}
            placeholder={EXAMPLES[assetClass][0]} />
          <div className="row" style={{ gap: 6, margin: "10px 0" }}>
            {EXAMPLES[assetClass].map((x) => <button type="button" key={x} className="chip" onClick={() => setText(x)}>{x}</button>)}
          </div>
          <button className="btn primary" disabled={busy !== null || text.trim().length < 3}>{busy === "compile" ? "Reading your plan…" : "Preview"}</button>
        </form>
      ) : (
        <div className="readback-card stack">
          <h3 style={{ margin: 0 }}>Here's exactly what I'll do:</h3>
          <Readback readback={compiled.readback} assumptions={compiled.assumptions} unsupported={compiled.unsupported} />
          <div className="row" style={{ gap: 8 }}>
            <button className="btn primary" disabled={busy !== null} onClick={create}>{busy === "create" ? "Creating…" : "Looks right — create"}</button>
            <button className="btn ghost" disabled={busy !== null} onClick={() => setCompiled(null)}>Edit</button>
          </div>
          <div className="faint" style={{ fontSize: 12 }}>It's created as a draft: you can backtest it, then press Start.</div>
        </div>
      )}
      {error ? <div style={{ marginTop: 10 }}><ErrorBox error={error} /></div> : null}

      <h3 style={{ marginTop: 24 }}>Your {assetClass} plans</h3>
      <ErrorBox error={listError} onRetry={load} />
      {list === null && !listError && <Skeleton lines={3} />}
      {list?.length === 0 && <Empty>No practice plans yet. Describe one above.</Empty>}
      <div className="stack" style={{ gap: 8 }}>
        {list?.map((s) => (
          <Link key={s.id} to={`/app/${assetClass}/practice/${s.id}`} className="list-card">
            <div className="row spread"><strong>{s.name}</strong><StatusBadge status={s.status} /></div>
            {legLines(s).map((l) => (
              <div key={l.symbol} className={`faint ${tone(l.pct)}`} style={{ fontSize: 13 }}>{l.text}</div>
            ))}
          </Link>
        ))}
      </div>
    </section>
  );
}
