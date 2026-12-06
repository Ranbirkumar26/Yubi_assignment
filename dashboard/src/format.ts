/** Number formatting for a pricing desk: fixed decimals, explicit nulls, no locale surprises. */

export function fixed(v: number | null | undefined, places: number): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "n/a";
  return v.toFixed(places);
}

export function pct(v: number | null | undefined, places = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "n/a";
  return `${(v * 100).toFixed(places)}%`;
}

export function bps(v: number | null | undefined, places = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "n/a";
  return `${v.toFixed(places)} bp`;
}

/** Thousands separators by hand so output is identical in every runtime locale. */
export function grouped(v: number, places = 0): string {
  const [int = "", frac] = Math.abs(v).toFixed(places).split(".");
  const withSep = int.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return `${v < 0 ? "-" : ""}${withSep}${frac !== undefined ? `.${frac}` : ""}`;
}

/** "Nice" axis ticks covering [lo, hi] with roughly `count` steps. */
export function ticks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const start = Math.ceil(lo / step) * step;
  const out: number[] = [];
  for (let t = start; t <= hi + step * 1e-9; t += step) out.push(Number(t.toPrecision(12)));
  return out;
}
