/** Typed client for the bondpricer service; every call throws ApiError with the engine message. */

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  const body: unknown = await res.json().catch(() => ({}));
  if (!res.ok) {
    const b = body as { detail?: unknown };
    const detail = typeof b.detail === "string" ? b.detail : JSON.stringify(b.detail ?? body);
    throw new ApiError(res.status, detail);
  }
  return body as T;
}

const post = <T>(path: string, payload: unknown) =>
  call<T>(path, { method: "POST", body: JSON.stringify(payload) });

export interface Health {
  status: string;
  backend: "rust" | "numpy";
  bonds: number;
}
export interface BondSummary {
  bond_id: string;
  instrument_type: string;
  maturity_date: string;
}
export interface PriceResult {
  bond_id: string;
  settlement: string;
  clean_price: number | null;
  dirty_price: number | null;
  accrued: number | null;
  ytm: number | null;
  ytw: number | null;
  worst: string;
  price_to_worst: number | null;
  mod_duration: number | null;
  mac_duration: number | null;
  convexity: number | null;
  dv01: number | null;
  z_spread_bps: number | null;
  error: string;
}
export interface TermSheetDoc {
  bond_id: string;
  issue_date: string;
  maturity_date: string;
  frequency: number;
  day_count: string;
  coupons: { from_date: string; rate: number }[];
  calls: { date: string; price: number }[];
  [k: string]: unknown;
}
export interface Cashflows {
  scenarios: { scenario: string; accrued: number | null; flows: { date: string; amount: number | null }[] }[];
}
export interface CurvePoint {
  t: number;
  df: number;
  zero: number;
  forward: number;
}
export interface CurveBody {
  curve_id: string;
  valuation_date: string;
  interpolation: string;
  quotes: { tenors: number[]; par_rates: number[] };
  points: CurvePoint[];
}
export interface KrdBody {
  key_tenors: number[];
  krd: number[];
  krd_sum: number;
  effective_duration: number;
  effective_convexity: number;
}
export interface ElasticityBody {
  n: number;
  elasticity: number;
  ci95: [number, number];
  clusters: number;
  pooled_ols: number;
  true_elasticity: number | null;
  holdout: { log_loss: number; log_loss_base: number };
  calibration: { lo: number; hi: number; n: number; mean_predicted: number; observed_rate: number }[];
  quote: { markup_bp: number | null; ci95_bp: [number, number] | null; reason: string };
}

export const api = {
  health: () => call<Health>("/healthz"),
  bonds: (limit = 200) => call<{ total: number; items: BondSummary[] }>(`/v1/bonds?limit=${limit}`),
  bond: (id: string) => call<TermSheetDoc>(`/v1/bonds/${encodeURIComponent(id)}`),
  cashflows: (id: string, settlement: string) =>
    call<Cashflows>(`/v1/bonds/${encodeURIComponent(id)}/cashflows?settlement=${settlement}`),
  batch: (items: { bond_id: string; settlement: string; yield: number }[]) =>
    post<{ count: number; backend: string; results: PriceResult[] }>("/v1/price/batch", { items }),
  curve: (id: string) => call<CurveBody>(`/v1/curves/${id}`),
  bootstrap: (valuation_date: string, tenors: number[], par_rates: number[], interpolation: string) =>
    post<CurveBody>("/v1/curves/bootstrap", { valuation_date, tenors, par_rates, interpolation }),
  krd: (bond_id: string, settlement: string) => post<KrdBody>("/v1/risk/krd", { bond_id, settlement }),
  elasticity: (panel_seed: number) =>
    post<ElasticityBody>("/v1/elasticity/fit", { panel_seed, n_rfq: 20000, n_boot: 60 }),
};
