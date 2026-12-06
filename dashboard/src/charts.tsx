import type { ReactNode } from "react";
import { ticks } from "./format";

export interface Series {
  name: string;
  color: string;
  points: { x: number; y: number }[];
  dashed?: boolean;
}

const W = 640;
const H = 280;
const M = { l: 56, r: 16, t: 12, b: 34 };

function extent(values: number[], pad: number): [number, number] {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || Math.abs(hi) || 1;
  return [lo - span * pad, hi + span * pad];
}

/** Hand-drawn SVG line chart: two dependencies fewer than a chart library and fully inspectable. */
export function LineChart(props: {
  series: Series[];
  xLabel: string;
  yLabel: string;
  yFormat?: (v: number) => string;
  xFormat?: (v: number) => string;
}): ReactNode {
  const all = props.series.flatMap((s) => s.points);
  if (all.length === 0) return <div className="muted">no data</div>;
  const [x0, x1] = extent(
    all.map((p) => p.x),
    0,
  );
  const [y0, y1] = extent(
    all.map((p) => p.y),
    0.08,
  );
  const sx = (x: number) => M.l + ((x - x0) / (x1 - x0 || 1)) * (W - M.l - M.r);
  const sy = (y: number) => H - M.b - ((y - y0) / (y1 - y0 || 1)) * (H - M.t - M.b);
  const yf = props.yFormat ?? ((v: number) => v.toPrecision(4));
  const xf = props.xFormat ?? ((v: number) => String(v));
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${props.yLabel} by ${props.xLabel}`}>
        {ticks(y0, y1, 5).map((t) => (
          <g key={`y${t}`}>
            <line x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={M.l - 6} y={sy(t) + 4} textAnchor="end" className="tick">
              {yf(t)}
            </text>
          </g>
        ))}
        {ticks(x0, x1, 6).map((t) => (
          <text key={`x${t}`} x={sx(t)} y={H - M.b + 16} textAnchor="middle" className="tick">
            {xf(t)}
          </text>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle" className="axis">
          {props.xLabel}
        </text>
        {props.series.map((s) => (
          <polyline
            key={s.name}
            fill="none"
            stroke={s.color}
            strokeWidth={1.8}
            strokeDasharray={s.dashed ? "5 3" : undefined}
            points={s.points.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}
          />
        ))}
      </svg>
      <figcaption>
        {props.series.map((s) => (
          <span key={s.name} className="legend">
            <i style={{ background: s.color }} />
            {s.name}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

export function BarChart(props: { labels: string[]; values: number[]; format?: (v: number) => string }): ReactNode {
  const f = props.format ?? ((v: number) => v.toFixed(2));
  const max = Math.max(...props.values, 1e-9);
  const bw = (W - M.l - M.r) / props.values.length;
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="bar chart">
        {props.values.map((v, i) => {
          const h = (Math.max(v, 0) / max) * (H - M.t - M.b - 14);
          const x = M.l + i * bw + bw * 0.15;
          return (
            <g key={props.labels[i]}>
              <rect x={x} y={H - M.b - h} width={bw * 0.7} height={h} className="bar" />
              <text x={x + bw * 0.35} y={H - M.b - h - 4} textAnchor="middle" className="tick">
                {f(v)}
              </text>
              <text x={x + bw * 0.35} y={H - M.b + 16} textAnchor="middle" className="tick">
                {props.labels[i]}
              </text>
            </g>
          );
        })}
        <line x1={M.l} x2={W - M.r} y1={H - M.b} y2={H - M.b} className="grid" />
      </svg>
    </figure>
  );
}
