import type { Tier, TierId } from "../types";

interface Props {
  tiers: Tier[];
  selected?: TierId;
  current?: TierId;
  paidEnabled: boolean;
  onSelect: (id: TierId) => void;
}

export default function TierCards({ tiers, selected, current, paidEnabled, onSelect }: Props) {
  return (
    <div className="grid">
      {tiers.map((t) => {
        const locked = t.is_paid && !paidEnabled;
        return (
          <div key={t.id} className={`card tier${selected === t.id ? " selected" : ""}`}
            onClick={() => !locked && onSelect(t.id)} role="button" aria-pressed={selected === t.id}>
            <div className="row spread">
              <h3 style={{ margin: 0 }}>{t.name}</h3>
              {current === t.id ? <span className="badge green">Current</span> : locked ? <span className="badge">Coming soon</span> : null}
            </div>
            <div className="price">{t.price_usd === 0 ? "Free" : `$${t.price_usd.toFixed(2)}`}<span className="muted" style={{ fontSize: 14, fontWeight: 400 }}>{t.is_paid ? " /mo" : ""}</span></div>
            <div className="muted" style={{ fontSize: 14 }}>{t.tagline}</div>
            <ul>{t.features.map((f) => <li key={f}>{f}</li>)}</ul>
          </div>
        );
      })}
    </div>
  );
}
