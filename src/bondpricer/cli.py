"""Command line entry point: run | gen | bench | validate | quote | serve | all."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from bondpricer.analytics.elasticity import fit_demand_elasticity
from bondpricer.analytics.panel import fit_fixed_effects, pooled_slope
from bondpricer.analytics.quoting import holdout_report, recommend_markup
from bondpricer.bench import run_benchmark, run_scaling
from bondpricer.datagen import VALUATION_DATE, generate, generate_rfq_panel, write_dataset
from bondpricer.engine import price_book
from bondpricer.io import load_curve, load_requests, load_termsheets, read_csv, result_rows, write_csv
from bondpricer.types import Row


def cmd_run(data: Path, out: Path) -> Row:
    book = load_termsheets(data / "termsheets.json")
    curve = load_curve(data / "curve_quotes.csv", VALUATION_DATE)
    results = price_book(book, load_requests(data / "quotes.csv"), curve)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "prices.csv", result_rows(results))
    ok = [r for r in results if not r.error]
    summary = {
        "data": str(data),
        "bonds": len(book),
        "requests": len(results),
        "priced": len(ok),
        "errors": len(results) - len(ok),
        "median_ytm_pct": float(np.median([r.ytm for r in ok]) * 100) if ok else None,
        "median_mod_duration": float(np.median([r.mod_duration for r in ok])) if ok else None,
        "callable_priced_to_call": sum(1 for r in ok if r.worst.startswith("CALL")),
    }
    rfq_path = data / "rfq_trades.csv"
    if rfq_path.exists():
        rfq = read_csv(rfq_path)
        fit = fit_demand_elasticity(
            np.array([float(r["mid_clean_price"]) for r in rfq]),
            np.array([float(r["quote_clean_price"]) for r in rfq]),
            np.array([float(r["quantity"]) for r in rfq]),
        )
        summary["demand_elasticity"] = {
            "estimate": fit.elasticity,
            "ci95": fit.ci95,
            "n": fit.n,
            "optimal_markup_bps": fit.optimal_markup_bps,
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def cmd_validate(data: Path) -> Row:
    """Recover the generator's true yields from clean prices (needs truth.csv)."""
    book = load_termsheets(data / "termsheets.json")
    results = price_book(book, load_requests(data / "quotes.csv"))
    truth = {r["bond_id"]: float(r["true_yield"]) for r in read_csv(data / "truth.csv")}
    errs = [abs(r.ytw - truth[r.bond_id]) for r in results if not r.error]
    return {
        "data": str(data),
        "bonds": len(results),
        "failures": sum(1 for r in results if r.error),
        "max_abs_yield_error": max(errs),
        "mean_abs_yield_error": float(np.mean(errs)),
    }


def cmd_quote(seed: int, n_rfq: int, n_boot: int) -> Row:
    """Elasticity with fixed effects, fill model holdout and the quoted markup on a synthetic RFQ panel."""
    panel = generate_rfq_panel(seed, n_rfq=n_rfq)
    x = np.log1p(panel.markup)
    controls = np.column_stack([panel.tier == 1, panel.tier == 2]).astype(float)
    fe = fit_fixed_effects(x, panel.size, panel.bond, panel.client, controls)
    hold = holdout_report(panel, seed)
    rec = recommend_markup(panel, size=5e6, tier=0, n_boot=n_boot, seed=seed)
    return {
        "seed": seed,
        "n_rfq": n_rfq,
        "true_elasticity": panel.true_elasticity,
        "elasticity_fixed_effects": {"estimate": fe.elasticity, "ci95": fe.ci95, "clusters": fe.n_clusters},
        "elasticity_pooled_ols": pooled_slope(x, panel.size),
        "holdout": {
            "log_loss": hold.log_loss_model,
            "log_loss_base_rate": hold.log_loss_base_rate,
            "brier": hold.brier_model,
            "brier_base_rate": hold.brier_base_rate,
        },
        "quote_5mm_real_money": {
            "markup_bp": rec.markup_bp,
            "ci95_bp": rec.ci95_bp,
            "reason": rec.reason,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondpricer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--data", type=Path, default=Path("data/sample"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p = sub.add_parser("gen")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bonds", type=int, default=500)
    p.add_argument("--rfq", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("validate")
    p.add_argument("--data", type=Path, required=True)
    p = sub.add_parser("bench")
    p.add_argument("--bonds", type=int, default=20000)
    p.add_argument("--scaling", action="store_true", help="throughput vs book size per backend")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("quote")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--rfq", type=int, default=20000)
    p.add_argument("--boot", type=int, default=200)
    p = sub.add_parser("all")
    p.add_argument("--data", type=Path, default=Path("data/sample"))
    p.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args(argv)

    if a.cmd == "run":
        print(json.dumps(cmd_run(a.data, a.out), indent=1))
    elif a.cmd == "gen":
        write_dataset(generate(a.seed, a.bonds, a.rfq), a.out)
        print(f"wrote dataset seed={a.seed} to {a.out}")
    elif a.cmd == "validate":
        print(json.dumps(cmd_validate(a.data), indent=1))
    elif a.cmd == "serve":
        import uvicorn  # imported lazily so the batch CLI does not pay for the web stack

        from bondpricer.service import create_app

        uvicorn.run(create_app(), host=a.host, port=a.port, log_level="info")
    elif a.cmd == "quote":
        print(json.dumps(cmd_quote(a.seed, a.rfq, a.boot), indent=1))
    elif a.cmd == "bench":
        print(json.dumps(run_scaling() if a.scaling else run_benchmark(a.bonds), indent=1))
    elif a.cmd == "all":
        print("== 1. price sample book ==")
        print(json.dumps(cmd_run(a.data, a.out), indent=1))
        print("== 2. out-of-sample validation (fresh seeds, yield recovery) ==")
        for seed in (999, 31337):
            with tempfile.TemporaryDirectory() as tmp:
                write_dataset(generate(seed, 2000, 3000), Path(tmp))
                v = cmd_validate(Path(tmp))
                print(json.dumps({"seed": seed, **v}))
                if v["failures"] or v["max_abs_yield_error"] > 1e-7:
                    print("VALIDATION FAILED", file=sys.stderr)
                    return 1
        print("== 3. elasticity panel and quoting ==")
        quote = cmd_quote(2026, 20000, 100)
        (a.out / "quote.json").write_text(json.dumps(quote, indent=1))
        print(json.dumps(quote, indent=1))
        print("== 4. benchmark ==")
        bench = run_benchmark()
        (a.out / "benchmark.json").write_text(json.dumps(bench, indent=1))
        print(json.dumps(bench, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
