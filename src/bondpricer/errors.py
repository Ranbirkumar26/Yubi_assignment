"""Typed error hierarchy so callers (and the batch engine) can separate bad
inputs from numerical failures and report per-bond instead of aborting a book."""


class BondPricerError(Exception):
    """Base class for all domain errors."""


class ScheduleError(BondPricerError):
    """Term sheet cannot be turned into a consistent cash-flow schedule."""


class PricingError(BondPricerError):
    """Request is well formed but cannot be priced (e.g. settlement after maturity)."""


class ConvergenceError(BondPricerError):
    """Root search failed or the target lies outside the attainable price range."""


class MarketDataError(BondPricerError):
    """Required market data (fixing, CPI print, curve point) is missing or outside its coverage."""
