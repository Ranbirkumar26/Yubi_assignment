import { useState, type ReactNode } from "react";
import { api, type BondSummary, type CurveBody, type PriceResult } from "./api";
import { BarChart, LineChart } from "./charts";
import { bps, fixed, grouped, pct } from "./format";
import { useAsync } from "./hooks";

export const VALUATION = "2026-01-15";
const settleFor = (issue: string) => (issue > VALUATION ? issue : VALUATION);

function Status(props: { error: string | null; loading: boolean }): ReactNode {
  if (props.error) return <div className="error">Request failed: {props.error}</div>;
  if (props.loading) return <div className="muted">Loading</div>;
  return null;
}

/* ---------------------------------------------------------------- Book */

export function Book(props: { onOpen: (id: string) => void }): ReactNode {
  const [yieldPct, setYieldPct] = useState("5.5");
  const [settlement, setSettlement] = useState(VALUATION);
  const [sortKey, setSortKey] = useState<keyof PriceResult>("bond_id");
  const [asc, setAsc] = useState(true);
  const [onlyErrors, setOnlyErrors] = useState(false);

  const priced = useAsync(async () => {
    const bonds = await api.bonds(200);
    const fixed = bonds.items.filter((b: BondSummary) => b.instrument_type === "FIXED");
    const y = Number(yieldPct) / 100;
    if (!Number.isFinite(y)) throw new Error("yield must be a number");
    const out = await api.batch(fixed.map((b) => ({ bond_id: b.bond_id, settlement, yield: y })));
    return out;
  }, [yieldPct, settlement]);

  const rows = [...(priced.data?.results ?? [])]
    .filter((r) => !onlyErrors || r.error)
    .sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      const cmp = typeof av === "number" && typeof bv === "number" ? av - bv : String(av ?? "").localeCompare(String(bv ?? ""));
      return asc ? cmp : -cmp;
    });
  const head = (key: keyof PriceResult, label: string, num = true) => (
    <th
      className={num ? "num sortable" : "sortable"}
      aria-sort={sortKey === key ? (asc ? "ascending" : "descending") : "none"}
      onClick={() => {
        if (sortKey === key) setAsc(!asc);
        else {
          setSortKey(key);
          setAsc(true);
        }
      }}
    >
      {label}
    </th>
  );
  return (
    <section>
      <h2>Book</h2>
      <div className="controls">
        <label>
          Yield (% p.a.)
          <input value={yieldPct} onChange={(e) => setYieldPct(e.target.value)} inputMode="decimal" />
        </label>
        <label>
          Settlement
          <input value={settlement} onChange={(e) => setSettlement(e.target.value)} />
        </label>
        <label className="check">
          <input type="checkbox" checked={onlyErrors} onChange={(e) => setOnlyErrors(e.target.checked)} />
          Errors only
        </label>
        <span className="muted">
          {priced.data ? `${grouped(priced.data.count)} priced on ${priced.data.backend} backend` : ""}
        </span>
      </div>
      <Status error={priced.error} loading={priced.loading} />
      <div className="tablewrap">
        <table>
          <thead>
            <tr>
              {head("bond_id", "Bond", false)}
              {head("clean_price", "Clean")}
              {head("accrued", "Accrued")}
              {head("ytm", "YTM")}
              {head("ytw", "YTW")}
              {head("worst", "Worst", false)}
              {head("mod_duration", "Mod dur")}
              {head("convexity", "Convexity")}
              {head("dv01", "DV01")}
              {head("error", "Status", false)}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.bond_id} className={r.error ? "bad" : ""} onClick={() => props.onOpen(r.bond_id)}>
                <td>
                  <button className="link" onClick={() => props.onOpen(r.bond_id)}>
                    {r.bond_id}
                  </button>
                </td>
                <td className="num">{fixed(r.clean_price, 4)}</td>
                <td className="num">{fixed(r.accrued, 4)}</td>
                <td className="num">{pct(r.ytm, 4)}</td>
                <td className="num">{pct(r.ytw, 4)}</td>
                <td>{r.worst}</td>
                <td className="num">{fixed(r.mod_duration, 3)}</td>
                <td className="num">{fixed(r.convexity, 2)}</td>
                <td className="num">{fixed(r.dv01, 5)}</td>
                <td>{r.error || "ok"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/* --------------------------------------------------------------- Bond */

export function BondDetail(props: { id: string }): ReactNode {
  const doc = useAsync(() => api.bond(props.id), [props.id]);
  const settle = doc.data ? settleFor(doc.data.issue_date) : null;
  const flows = useAsync(
    () => (settle ? api.cashflows(props.id, settle) : Promise.resolve(null)),
    [props.id, settle],
  );
  const curve = useAsync(async () => {
    if (!settle) return null;
    const ys = Array.from({ length: 40 }, (_, i) => 0.005 + i * 0.0035);
    const res = await api.batch(ys.map((y) => ({ bond_id: props.id, settlement: settle, yield: y })));
    return res.results.map((r, i) => ({ y: ys[i] ?? 0, price: r.clean_price, err: r.error }));
  }, [props.id, settle]);
  const krd = useAsync(() => (settle ? api.krd(props.id, settle) : Promise.resolve(null)), [props.id, settle]);

  const pts = (curve.data ?? []).filter((p) => p.price !== null).map((p) => ({ x: p.y * 100, y: p.price ?? 0 }));
  return (
    <section>
      <h2>{props.id}</h2>
      <Status error={doc.error} loading={doc.loading} />
      {doc.data && (
        <dl className="facts">
          <dt>Issue</dt>
          <dd>{doc.data.issue_date}</dd>
          <dt>Maturity</dt>
          <dd>{doc.data.maturity_date}</dd>
          <dt>Coupon</dt>
          <dd>{doc.data.coupons.map((c) => pct(c.rate, 3)).join(" then ")}</dd>
          <dt>Frequency</dt>
          <dd>{doc.data.frequency} per year</dd>
          <dt>Day count</dt>
          <dd>{doc.data.day_count}</dd>
          <dt>Calls</dt>
          <dd>{doc.data.calls.length ? doc.data.calls.map((c) => `${c.date} @ ${c.price}`).join(", ") : "none"}</dd>
          <dt>Settlement used</dt>
          <dd>{settle}</dd>
        </dl>
      )}
      <h3>Price against yield</h3>
      <Status error={curve.error} loading={curve.loading} />
      <LineChart
        series={[{ name: "clean price", color: "#1f5fbf", points: pts }]}
        xLabel="yield (%)"
        yLabel="clean price"
        yFormat={(v) => v.toFixed(1)}
        xFormat={(v) => v.toFixed(1)}
      />
      <h3>Key-rate durations</h3>
      <Status error={krd.error} loading={krd.loading} />
      {krd.data && (
        <>
          <BarChart labels={krd.data.key_tenors.map((t) => `${t}y`)} values={krd.data.krd} format={(v) => v.toFixed(2)} />
          <p className="muted">
            Sum {fixed(krd.data.krd_sum, 4)} equals effective duration {fixed(krd.data.effective_duration, 4)}; convexity{" "}
            {fixed(krd.data.effective_convexity, 2)}.
          </p>
        </>
      )}
      <h3>Cash flows</h3>
      <Status error={flows.error} loading={flows.loading} />
      {flows.data && (
        <div className="tablewrap short">
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th className="num">Amount per 100</th>
              </tr>
            </thead>
            <tbody>
              {(flows.data.scenarios[0]?.flows ?? []).map((f) => (
                <tr key={f.date}>
                  <td>{f.date}</td>
                  <td className="num">{fixed(f.amount, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/* -------------------------------------------------------------- Curves */

const KINDS = ["LOG_LINEAR_DF", "LINEAR_ZERO", "MONOTONE_CONVEX"] as const;
const COLORS = ["#1f5fbf", "#c2410c", "#15803d"];

export function Curves(): ReactNode {
  const curves = useAsync(async () => {
    const base = await api.curve("default");
    return Promise.all(
      KINDS.map((k) => api.bootstrap(base.valuation_date, base.quotes.tenors, base.quotes.par_rates, k)),
    );
  }, []);
  const build = (pick: "zero" | "forward") =>
    (curves.data ?? []).map((c: CurveBody, i) => ({
      name: c.interpolation,
      color: COLORS[i] ?? "#000",
      points: c.points.map((p) => ({ x: p.t, y: p[pick] * 100 })),
    }));
  return (
    <section>
      <h2>Curves</h2>
      <p className="muted">
        The same par quotes bootstrapped with three interpolators. Zero rates agree at the knots; forwards, and so
        every FRN and swap valuation, do not.
      </p>
      <Status error={curves.error} loading={curves.loading} />
      <h3>Zero rate (%)</h3>
      <LineChart series={build("zero")} xLabel="tenor (years)" yLabel="zero rate" yFormat={(v) => v.toFixed(2)} />
      <h3>Instantaneous forward (%)</h3>
      <LineChart series={build("forward")} xLabel="tenor (years)" yLabel="forward" yFormat={(v) => v.toFixed(2)} />
    </section>
  );
}

/* ---------------------------------------------------------- Elasticity */

export function Elasticity(): ReactNode {
  const [seed, setSeed] = useState(2026);
  const fit = useAsync(() => api.elasticity(seed), [seed]);
  const d = fit.data;
  return (
    <section>
      <h2>Demand elasticity and quoting</h2>
      <div className="controls">
        <label>
          Panel seed
          <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
        </label>
        <span className="muted">Synthetic RFQ panel with a known truth; pooled OLS is confounded by bond liquidity.</span>
      </div>
      <Status error={fit.error} loading={fit.loading} />
      {d && (
        <>
          <table className="compact">
            <thead>
              <tr>
                <th>Estimator</th>
                <th className="num">Elasticity</th>
                <th className="num">95% interval</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Truth (generator)</td>
                <td className="num">{fixed(d.true_elasticity, 1)}</td>
                <td className="num">n/a</td>
              </tr>
              <tr>
                <td>Bond fixed effects, client-clustered</td>
                <td className="num">{fixed(d.elasticity, 1)}</td>
                <td className="num">
                  {fixed(d.ci95[0], 1)} to {fixed(d.ci95[1], 1)}
                </td>
              </tr>
              <tr className="bad">
                <td>Pooled OLS</td>
                <td className="num">{fixed(d.pooled_ols, 1)}</td>
                <td className="num">no valid interval</td>
              </tr>
            </tbody>
          </table>
          <h3>Quote for a 5mm real-money RFQ</h3>
          <p>
            {d.quote.markup_bp === null
              ? `Withheld: ${d.quote.reason}`
              : `${bps(d.quote.markup_bp, 2)} (95% bootstrap interval ${bps(d.quote.ci95_bp?.[0], 2)} to ${bps(d.quote.ci95_bp?.[1], 2)})`}
          </p>
          <h3>Fill model calibration on holdout</h3>
          <p className="muted">
            Log loss {fixed(d.holdout.log_loss, 4)} against {fixed(d.holdout.log_loss_base, 4)} for the base rate.
          </p>
          <LineChart
            series={[
              { name: "perfect", color: "#9ca3af", dashed: true, points: [{ x: 0, y: 0 }, { x: 1, y: 1 }] },
              {
                name: "observed",
                color: "#1f5fbf",
                points: d.calibration.map((c) => ({ x: c.mean_predicted, y: c.observed_rate })),
              },
            ]}
            xLabel="predicted fill probability"
            yLabel="observed fill rate"
            yFormat={(v) => v.toFixed(2)}
            xFormat={(v) => v.toFixed(2)}
          />
        </>
      )}
    </section>
  );
}
