# AI assistance audit log

Tool: Claude Code (Claude Sonnet 5.5, earlier phases Opus 5.5). Every change was verified by running the test suite; the entries below are cases where the first output was wrong.

| # | Flaw in AI output | How it was caught | Fix |
| - | --- | --- | --- |
| 1 | Elasticity reported `m* = -1/(1+e)` whenever `e < -1`. Truth `e = -0.5` gave estimate `-2.09`, CI `[-4.8, 0.6]`, a spurious 92% markup. | Property test on a weakly elastic synthetic book | Quote only when the whole CI is below -1 (v1); in v2 only when the slope is negative in at least 97.5% of client-cluster bootstrap resamples |
| 2 | Scenario builder double-scaled cash flows and normalised accrued with a self-cancelling expression. | Annuity closed form disagreed | One explicit rebase by outstanding balance |
| 3 | A 30/360 test expected 183/360 for 28 Feb to 31 Aug. | Convention gives 180/360 (month-end February makes d1 = 30) | Test was wrong, not the code |
| 4 | Hull-White lattice copied the textbook `j_max` truncation. It assumes uniform steps and produced negative branching probabilities with variable step lengths. | Calibration test (tree must reprice discount bonds) failed for irregular grids | Removed truncation; branch to nearest node, which keeps `p >= 1/24` |
| 5 | Assumed street compounding for all Treasury notes. 25 of 726 auctions missed the published yield by up to 1e-3 percent. | Market snapshot repricing | Treasury discounts the first fractional period with simple interest; added `stub_compounding` with a negative-control test |
| 6 | Pooled OLS for elasticity. On a panel where wider quotes go to illiquid bonds it was biased toward zero. | Synthetic panel with known true elasticity and confounding | Bond fixed effects (within estimator), tier controls, CR1 standard errors clustered by client |
| 7 | FRN discount margin sign: assumed positive when the bond is below par. The solver's additive shift is negative there. | API test | Exposed `margin_shift_bps` and `curve_discount_margin_bps` separately and documented the sign |
| 8 | Performance claim: assumed the compiled kernel would dominate. Profile showed schedule hashing and row assembly in Python dominating the earlier engine. | cProfile | Per-bond cash-plan cache; benchmark now reports the honest 1.2x to 4x Rust gain |
| 9 | Assumed a cold Docker build would fit the 3 minute budget. | First cold build with the Node stage failed after 11m46s | Root cause was a full host disk (Docker store I/O error), not the Dockerfile. Later measured locally: a cold `--no-cache` build takes 5m54s, mostly network pulls. Fixed by publishing a multi-arch image to GHCR from CI; `make run` now takes 1m46s from a clean state |

## Where the AI was not trusted

Numerical conventions (Treasury stub rule, ex-coupon, ILB lag), calendar rules and the QuantLib parity tolerances were checked against sources or the library rather than accepted from the model.
