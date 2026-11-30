// Quote drawer: price chart, the AI's rank and drivers, and a shortcut to practice with the symbol.

import { useState } from "react";
import { api } from "../api";
import type { Quote, QuoteRange } from "../api-types/v2";
import { f, tone } from "../lib/format";
import LineChart from "./LineChart";
import { DriverChips } from "./AiPicks";
import { Drawer, ErrorBox, Skeleton, Tabs, useLoad } from "./ui";

const RANGES = ["1D", "1W", "1M", "1Y", "5Y"] as const;

export function chartLabel(iso: string, intraday: boolean) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return intraday ? d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }) : d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "2-digit" });
}

interface Props {
  symbol: string;
  onClose: () => void;
  onPractice?: (symbol: string) => void;
}

export default function QuoteDrawer({ symbol, onClose, onPractice }: Props) {
  const [range, setRange] = useState<QuoteRange>("1M");
  const q = useLoad(() => api.get<Quote>(`/markets/quote?symbol=${encodeURIComponent(symbol)}&range=${range}`), [symbol, range]);
  const quote = q.data?.symbol === symbol ? q.data : null;
  const pts = quote?.points ?? [];
  const up = pts.length > 1 ? pts[pts.length - 1].price >= pts[0].price : true;

  return (
    <Drawer onClose={onClose} title={
      <div>
        <div className="row" style={{ gap: 8 }}><h2 style={{ margin: 0 }}>{symbol}</h2>{quote?.options_enabled && <span className="badge">Options</span>}</div>
        <div className="muted" style={{ fontSize: 13, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{quote?.name}</div>
      </div>
    }>
      <ErrorBox error={q.error} onRetry={q.reload} />
      {!quote && !q.error && <Skeleton lines={6} />}
      {quote && (
        <div className="stack" style={{ gap: 16 }}>
          <div className="row" style={{ alignItems: "baseline" }}>
            <span className="num" style={{ fontSize: 28, fontWeight: 700 }}>{f.price(quote.price)}</span>
            <span className={`num ${tone(quote.change_pct)}`}>{f.pct(quote.change_pct, 2, true)} today</span>
          </div>
          <Tabs label="Chart range" value={range} options={RANGES} onChange={setRange} />
          <div style={{ opacity: q.loading ? 0.5 : 1 }}>
            <LineChart height={220} labels={pts.map((p) => chartLabel(p.t, range === "1D" || range === "1W"))}
              series={[{ name: symbol, color: up ? "#22c55e" : "#f87171", values: pts.map((p) => p.price) }]} format={(v) => f.price(v)} />
          </div>
          <div className="metric stack" style={{ gap: 8 }}>
            <div className="label">AI ranking</div>
            {quote.pick ? (
              <>
                <div><strong className="num">#{quote.pick.rank}</strong> <span className="muted">· better than {Math.round(quote.pick.percentile)}% of the market</span></div>
                <DriverChips drivers={quote.pick.drivers} />
                {quote.pick.expected_edge_annual != null && <div className="faint" style={{ fontSize: 12 }}>Measured edge for picks ranked like this: {f.frac(quote.pick.expected_edge_annual, 1, true)}/yr vs the average stock</div>}
              </>
            ) : <div className="faint" style={{ fontSize: 14 }}>Not ranked by the model (outside the liquid universe it scores, or the model hasn't run yet).</div>}
          </div>
          {onPractice && (
            <button className="btn primary block" onClick={() => onPractice(symbol)}>Practice with {symbol}</button>
          )}
        </div>
      )}
    </Drawer>
  );
}
