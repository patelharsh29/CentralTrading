import { useMemo, useState } from "react";

export interface Series {
  name: string;
  color: string;
  values: number[];
}

interface Props {
  labels: string[];
  series: Series[];
  height?: number;
  format?: (v: number) => string;
}

/** Dependency-free responsive SVG line chart with a hover crosshair. */
export default function LineChart({ labels, series, height = 280, format = (v) => v.toFixed(2) }: Props) {
  const width = 900;
  const pad = { top: 12, right: 12, bottom: 26, left: 64 };
  const [hover, setHover] = useState<number | null>(null);

  const { min, max } = useMemo(() => {
    const all = series.flatMap((s) => s.values).filter(Number.isFinite);
    const lo = Math.min(...all), hi = Math.max(...all);
    const span = hi - lo || Math.abs(hi) || 1;
    return { min: lo - span * 0.05, max: hi + span * 0.05 };
  }, [series]);

  const n = labels.length;
  if (n < 2) return <div className="muted">Not enough data to chart.</div>;
  const x = (i: number) => pad.left + (i / (n - 1)) * (width - pad.left - pad.right);
  const y = (v: number) => pad.top + (1 - (v - min) / (max - min)) * (height - pad.top - pad.bottom);
  const ticks = Array.from({ length: 5 }, (_, i) => min + ((max - min) * i) / 4);
  // De-duplicated: with only a few points (a fresh LIVE chart) the indices collide.
  const xTicks = [...new Set([0, Math.floor(n / 3), Math.floor((2 * n) / 3), n - 1])].filter((i) => i >= 0);

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * width;
    const i = Math.round(((px - pad.left) / (width - pad.left - pad.right)) * (n - 1));
    setHover(Math.max(0, Math.min(n - 1, i)));
  };

  return (
    <div>
      <svg className="chart" viewBox={`0 0 ${width} ${height}`} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.left} x2={width - pad.right} y1={y(t)} y2={y(t)} stroke="#222228" />
            <text x={pad.left - 8} y={y(t) + 4} fill="#6b6b73" fontSize="11" textAnchor="end">{format(t)}</text>
          </g>
        ))}
        {xTicks.map((i) => (
          <text key={i} x={x(i)} y={height - 6} fill="#6b6b73" fontSize="11" textAnchor="middle">{labels[i]}</text>
        ))}
        {series.map((s) => (
          <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round"
            points={s.values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} />
        ))}
        {hover !== null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={pad.top} y2={height - pad.bottom} stroke="#3a3a42" />
            {series.map((s) => <circle key={s.name} cx={x(hover)} cy={y(s.values[hover])} r="4" fill={s.color} />)}
          </g>
        )}
      </svg>
      <div className="legend row spread">
        <div className="row">
          {series.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}
        </div>
        {hover !== null && (
          <span>{labels[hover]} · {series.map((s) => `${s.name}: ${format(s.values[hover])}`).join(" · ")}</span>
        )}
      </div>
    </div>
  );
}
