# Validation

Self-consistency alone does not show agreement with the market, so three external anchors are used. None needs the network during tests.

| Anchor | What it covers | Result |
| --- | --- | --- |
| QuantLib 1.44 (dev dependency) | calendars 2000-2045, day counts, schedules, accrued, price/yield, duration, convexity, FRN with caps and floors, callable via tree engine | day count, schedule and pricing agree to 1e-9; FRN to 1e-6; callable within 1.1e-3 per 100 (asserted 2e-3, discretisation gap) |
| US Treasury auction snapshots (`data/market/`, fetched by `scripts/fetch_treasury.py`) | 726 notes and bonds, 2018-2026 | with `SIMPLE` stub all 726 match the published yield to 4e-7 percent |
| Treasury FRN snapshot | 109 auctions | exact (below 5e-5 percent) at a period start; mid-period reopenings within 2e-3 percent because the current fixing is not in the snapshot |
| TIPS snapshot plus CPI-U | 106 auctions | real price 1e-6, index ratio 5e-6; 2 skipped because the October 2025 CPI print does not exist |
| Published worked examples | ISDA day-count examples, 31 CFR 356 App. B, textbook stubs | golden tests in `tests/golden/` |

## Findings that came from validation

- Reopenings priced 1e-3 percent off under compound stub discounting. Cause: Treasury discounts the first fractional period with simple interest. Added `stub_compounding`.
- QuantLib measures yield time to the adjusted payment date. Documented and parity tests configured accordingly.
- Good Friday is open for the US government bond market when it falls on the 1st to 7th (jobs report rule). Encoded after a calendar mismatch.

## What is not validated externally

- No QuantLib parity for inflation-linked bonds (heavy setup; the Treasury data is the stronger anchor).
- Indian G-sec prices: no machine readable auction snapshot yet; deferred.
- Elasticity analytics are validated against known synthetic truth only.
