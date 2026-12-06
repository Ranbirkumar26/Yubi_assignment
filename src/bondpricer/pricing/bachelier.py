"""Normal (Bachelier) option formulas on a forward.

Normal rather than lognormal vol because rate options must stay defined at zero and negative
forwards.  All values are undiscounted expectations under the forward measure, per unit notional.
"""

from __future__ import annotations

import math

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def _pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def call(forward: float, strike: float, std: float) -> float:
    """E[max(F - K, 0)] with F ~ N(forward, std^2); std = sigma * sqrt(T)."""
    if std <= 0.0:
        return max(forward - strike, 0.0)
    d = (forward - strike) / std
    return (forward - strike) * _cdf(d) + std * _pdf(d)


def put(forward: float, strike: float, std: float) -> float:
    """E[max(K - F, 0)]; put-call parity: call - put == F - K exactly."""
    if std <= 0.0:
        return max(strike - forward, 0.0)
    d = (forward - strike) / std
    return (strike - forward) * _cdf(-d) + std * _pdf(d)
