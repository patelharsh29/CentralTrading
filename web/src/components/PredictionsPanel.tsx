import { useEffect, useState, type FormEvent } from "react";
import { api, ApiError, fmt } from "../api";
import type { PredictionsResponse } from "../types";

interface Props {
  symbols: string[];
  editable?: boolean;
  onChange?: (symbols: string[]) => void;
  /** False on strategies that don't use the prediction model at all. */
  usesPredictions?: boolean;
}

/** The model's current call per stock, what drove it, and how often it has been right. */
export default function PredictionsPanel({ symbols, editable, onChange, usesPredictions = true }: Props) {
  const [data, setData] = useState<PredictionsResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [draft, setDraft] = useState(symbols.join(", "));
  const key = symbols.join(",");

  useEffect(() => {
    if (!key) return;
    setLoading(true);
    setError("");
    api.get<PredictionsResponse>(`/trading/predictions?symbols=${encodeURIComponent(key)}`)
      .then(setData)
      .catch((e) => setError(e instanceof ApiError && e.status === 403 ? e.message : `Predictions unavailable: ${(e as Error).message}`))
      .finally(() => setLoading(false));
  }, [key]);

  function submit(e: FormEvent) {
    e.preventDefault();
    onChange?.(draft.split(",").map((x) => x.trim().toUpperCase()).filter(Boolean).slice(0, 12));
  }

  const overall = data?.overall;
  return (
    <div className="card stack">
      <div className="row spread">
        <h2 style={{ margin: 0 }}>AI predictions</h2>
        {editable && (
          <form className="row" onSubmit={submit}>
            <input style={{ width: 240 }} value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="AAPL, MSFT, NVDA" />
            <button className="btn">Predict</button>
          </form>
        )}
      </div>
      {loading && <div className="muted">Training on {symbols.length} stock{symbols.length > 1 ? "s" : ""} and scoring its past calls…</div>}
      {error && <div className="notice">{error}</div>}
      {data && !loading && (
        <>
          <div className={data.trading_on_predictions && usesPredictions ? "notice" : "error"} style={{ fontSize: 14 }}>
            {!usesPredictions
              ? "This strategy doesn't use AI predictions (it was created before they became the default). Build a new strategy to trade on them."
              : data.trading_on_predictions
              ? "Predictions are trading: their past calls show real skill, so they drive most of each position."
              : `Predictions are NOT trading right now. On ${overall?.calls ?? 0} past calls they were right ${fmt.pct(overall?.accuracy ?? 0, 0)} of the time vs ${fmt.pct(overall?.base_rate ?? 0, 0)} by always guessing the common outcome (AUC ${overall?.auc?.toFixed(2) ?? "n/a"}; needs ≥ ${data.gate.min_auc}). Strategies use trend, news and a long bias until that changes.`}
          </div>
          <div className="grid">
            {data.predictions.map((p) => {
              const up = p.prob_up >= 0.5;
              const tr = p.track_record;
              return (
                <div key={p.symbol} className="metric stack" style={{ gap: 8 }}>
                  <div className="row spread">
                    <strong style={{ fontSize: 18 }}>{p.symbol}</strong>
                    <span className={`badge ${up ? "green" : "red"}`}>{fmt.pct(p.prob_up, 0)} chance up</span>
                  </div>
                  <div style={{ height: 6, background: "var(--bg)", borderRadius: 4 }}>
                    <div style={{ width: `${p.prob_up * 100}%`, height: 6, borderRadius: 4, background: up ? "var(--gain)" : "var(--loss)" }} />
                  </div>
                  <div className="faint" style={{ fontSize: 12 }}>
                    Chance it rises ~{fmt.pct(p.move_pct)} before falling ~{fmt.pct(p.move_pct)} within {p.horizon_days} trading days.
                  </div>
                  <div style={{ fontSize: 13 }}>
                    {p.drivers.slice(0, 3).map((d) => (
                      <div key={d.factor} className="row spread">
                        <span className="muted">{d.factor}</span>
                        <span className={d.effect >= 0 ? "gain" : "loss"}>{d.effect >= 0 ? "+" : ""}{(d.effect * 100).toFixed(0)} pts</span>
                      </div>
                    ))}
                  </div>
                  <div className="faint" style={{ fontSize: 12 }}>
                    1-mo {fmt.pct(p.snapshot.return_1m)} · RSI {p.snapshot.rsi.toFixed(0)} · news {p.snapshot.news_sentiment >= 0 ? "+" : ""}
                    {p.snapshot.news_sentiment.toFixed(2)} ({p.snapshot.news_last_week} stories this week)
                  </div>
                  {tr.accuracy !== undefined && (
                    <div className="faint" style={{ fontSize: 12 }}>
                      Track record: right {fmt.pct(tr.accuracy, 0)} of {tr.calls} past calls (always-guess: {fmt.pct(tr.base_rate ?? 0, 0)})
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <p className="faint" style={{ fontSize: 12, margin: 0 }}>
            Past calls are out-of-sample: each was made by a model trained only on earlier data (history from {data.history_start}).
            News history currently starts {data.predictions[0]?.news_since ?? "n/a"}, so news effects are learned from that period only.
            Predictions are probabilities, not guarantees.
          </p>
        </>
      )}
    </div>
  );
}
