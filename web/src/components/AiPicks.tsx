// Today's AI picks: the top of the model's ranking with the reasons behind each.

import type { Driver, ModelPicks } from "../api-types/v2";
import { factorName } from "../lib/format";
import { Empty, Skeleton } from "./ui";

export function DriverChips({ drivers, max = 3 }: { drivers: Driver[]; max?: number }) {
  if (!drivers?.length) return null;
  return (
    <div className="row" style={{ gap: 6 }}>
      {drivers.slice(0, max).map((d) => (
        <span key={d.factor} className={`chip static ${d.effect === "+" ? "chip-gain" : "chip-loss"}`}>{factorName(d.factor)} {d.effect}</span>
      ))}
    </div>
  );
}

interface Props {
  model: ModelPicks | null;
  loading: boolean;
  onSelect: (symbol: string) => void;
  onShowAll: () => void;
}

export default function AiPicks({ model, loading, onSelect, onShowAll }: Props) {
  const picks = (model?.picks ?? []).slice(0, 25);
  const maxScore = Math.max(...picks.map((p) => Math.abs(p.score)), 1e-9);
  return (
    <section className="card">
      <div className="row spread" style={{ marginBottom: 8 }}>
        <div>
          <h2 style={{ margin: 0 }}>Today's AI picks</h2>
          {model?.as_of && <div className="faint" style={{ fontSize: 13 }}>Ranked {model.universe_size} names · data as of {model.as_of.slice(0, 10)}</div>}
        </div>
        {picks.length > 0 && <button className="btn ghost small" onClick={onShowAll}>Show all ranked</button>}
      </div>
      {model?.model_used === "index" && picks.length > 0 && (
        <p className="faint" style={{ fontSize: 13, margin: "0 0 8px" }}>
          For information only: these rankings haven't beaten the market out of sample, so the auto-trader isn't trading them.
        </p>
      )}
      {loading && !model && <Skeleton lines={6} />}
      {model && picks.length === 0 && <Empty>{model.running ? "The model is ranking the market now. This takes a few minutes." : model.message ?? "No picks yet."}</Empty>}
      {picks.length > 0 && (
        <ol className="picks">
          {picks.map((p) => (
            <li key={p.symbol}>
              <button className="pick-row" onClick={() => onSelect(p.symbol)}>
                <span className="pick-rank num">{p.rank}</span>
                <span className="pick-name">
                  <strong>{p.symbol}</strong>
                  <span className="faint">{p.name ?? ""}</span>
                </span>
                <span className="pick-bar" aria-label={`score ${p.score.toFixed(2)}`}>
                  <span style={{ width: `${Math.max(4, (Math.max(p.score, 0) / maxScore) * 100)}%` }} />
                </span>
                <span className="pick-drivers"><DriverChips drivers={p.drivers} max={2} /></span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
