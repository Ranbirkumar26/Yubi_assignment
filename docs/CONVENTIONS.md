# Conventions and formulas

## Yield and price
Nominal annual yield `y`, compounded at the coupon frequency `f`. Dirty price per 100 of outstanding face:

    P = sum_j CF_j (1 + y/f)^-(w + j)

`w` is the accrual fraction from settlement to the next coupon, in coupon periods (below 1 in a short stub, above 1 in a long stub). Clean = dirty - accrued. Prices are per 100 of outstanding balance, so amortising bonds stay comparable.

The stub fraction can use simple interest (`stub_compounding = SIMPLE`, 31 CFR 356 Appendix B, US Treasury) or compound interest (`COMPOUND`, street and ICMA, default). Using the wrong one misses published Treasury yields by up to 1e-3 percent; a negative-control test keeps that visible.

## Day counts
ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (by overlap with the regular coupon grid), 30/360 US, 30E/360, 30E/360 ISDA. Yield time is measured on unadjusted accrual dates, so business-day adjustment moves the payment date but not the yield exponent. QuantLib measures to the adjusted payment date; parity tests set its payment convention to Unadjusted and say so.

Known quantified difference: 30/360 US settling on the 31st gives a stub of 225/360 here and 224/360 in QuantLib. About 1e-4 of price, on those dates only.

## Calendars
TARGET and US_GOVT are rule based and match QuantLib over 2000 to 2045. Indian settlement holidays are data based with explicit coverage (2025); a query outside coverage raises. It never assumes "no holidays".

## Ex-coupon
N business days before the payment date. Inside the period accrued is negative and the live coupon is excluded from the cash flows.

## Curves
Bootstrap is a global Newton solve so non-local interpolators reprice every input quote. Interpolators: log-linear discount factor, linear zero, monotone convex (Hagan-West). Multi-curve: discount curve from deposits and OIS, projection curve from index swaps on top of it.

## Risk
Duration, convexity and DV01 are analytic. Key-rate durations use tent bumps on zero rates with the Z-spread held fixed; the tents partition unity, so the KRD sum equals effective duration.

## Floating-rate notes
Fixing in advance, forwards projected over unadjusted accrual dates, caps and floors as Bachelier caplets on the forward (valid for negative rates). `required_margin` is curve based; `flat_index_margin` follows the Treasury convention (fixed bond at index plus spread, DM = yield - index).

## Inflation-linked
Reference CPI with a three-month lag and daily interpolation, index ratio, real-yield quotation, nominal valuation against a breakeven curve, deflation floor as a normal put on the index ratio. A missing CPI print raises `MarketDataError`; no fallback is applied silently.

## Embedded options
Hull-White one factor trinomial lattice calibrated to the curve by forward induction (it reprices every discount bond to 1e-12). Bermudan exercise on coupon dates, evaluated on the continuation value excluding that date's coupon. OAS is a parallel zero-rate shift applied before calibration. Effective duration and convexity bump the curve with recalibration at fixed OAS.
