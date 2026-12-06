"""Prometheus text exposition without a client library.

Three series are enough to run the service: request count by route and status, latency
histogram by route, and in-flight gauge.  Written by hand because the exposition format is a
dozen lines and `prometheus_client` would add a dependency (plus its global registry, which
makes test isolation awkward).  Routes are the matched path template, never the raw URL, so
label cardinality stays bounded.
"""

from __future__ import annotations

import threading
from collections import defaultdict

BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count: dict[tuple[str, str, int], int] = defaultdict(int)
        self._hist: dict[str, list[int]] = defaultdict(lambda: [0] * (len(BUCKETS) + 1))
        self._sum: dict[str, float] = defaultdict(float)
        self._inflight = 0

    def start(self) -> None:
        with self._lock:
            self._inflight += 1

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            self._inflight -= 1
            self._count[(method, route, status)] += 1
            h = self._hist[route]
            for i, edge in enumerate(BUCKETS):
                if seconds <= edge:
                    h[i] += 1
            h[-1] += 1  # +Inf bucket equals the total count
            self._sum[route] += seconds

    def render(self) -> str:
        with self._lock:
            lines = [
                "# HELP bondpricer_requests_total HTTP requests by route and status.",
                "# TYPE bondpricer_requests_total counter",
            ]
            for (method, route, status), n in sorted(self._count.items()):
                lines.append(
                    f'bondpricer_requests_total{{method="{method}",route="{route}",status="{status}"}} {n}'
                )
            lines += [
                "# HELP bondpricer_request_seconds Request latency.",
                "# TYPE bondpricer_request_seconds histogram",
            ]
            for route, h in sorted(self._hist.items()):
                for edge, n in zip(BUCKETS, h, strict=False):
                    lines.append(f'bondpricer_request_seconds_bucket{{route="{route}",le="{edge}"}} {n}')
                lines.append(f'bondpricer_request_seconds_bucket{{route="{route}",le="+Inf"}} {h[-1]}')
                lines.append(f'bondpricer_request_seconds_sum{{route="{route}"}} {self._sum[route]:.9f}')
                lines.append(f'bondpricer_request_seconds_count{{route="{route}"}} {h[-1]}')
            lines += [
                "# HELP bondpricer_inflight_requests Requests currently being served.",
                "# TYPE bondpricer_inflight_requests gauge",
                f"bondpricer_inflight_requests {self._inflight}",
            ]
        return "\n".join(lines) + "\n"
