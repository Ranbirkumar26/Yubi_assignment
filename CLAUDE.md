# Yubi Problem 1: bond pricing platform

Decision log, deferred features and conventions for this repo. Read before asking questions it answers.

## Decisions
- 2026-12-06: Problem 1 (bond pricing), Python 3.12 + uv, deps pinned with == in pyproject and uv.lock.
- v1 scoped for a same-day cutoff and pushed; deadline then moved to next week, so v2 expands scope (see plan: service, dashboard, Rust kernel, QuantLib parity, FRN, ILB, OAS).
- Yield convention: nominal annual, compounded at coupon frequency; coupon ownership decided on unadjusted accrual dates; prices per 100 of outstanding face.
- Schedule generation lives in `instruments/` (it consumes the term sheet), not `conventions/`, to keep layering one-directional: conventions <- instruments <- market <- pricing <- engine.
- Optimal markup is quoted only when the whole 95% CI of the elasticity is below -1 (a noisy e < -1 produced a spurious 92% markup in v1 testing).
- Determinism: within a backend, results are bitwise identical across batch composition and thread count; across backends parity is 1e-13 relative.
- Free tier only: no paid services.
- macOS note: iCloud-synced Desktop can flag venv `.pth` files hidden so Python ignores them; pytest uses `pythonpath = ["src", "tests"]` and Makefile uses PYTHONPATH.

## Deferred (not rejected)
- Indian G-sec auction snapshot if RBI releases are not machine readable.
- Postgres persistence for the service (in-memory repository for now).
- Credit-risky / option-adjusted callable with stochastic credit.

## Conventions
- No emojis, no em dashes in docs, UI copy, commits.
- Comments explain why, not what. ruff + mypy strict must pass; tests green at every commit.
