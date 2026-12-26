"""Простейшие счётчики сервиса (в проде их заменил бы Prometheus)."""
from __future__ import annotations

import threading
import time
from collections import defaultdict


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = defaultdict(int)
        self._latency_sum = 0.0
        self._latency_n = 0

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] += n

    def observe_latency(self, seconds: float) -> None:
        with self._lock:
            self._latency_sum += seconds
            self._latency_n += 1

    def snapshot(self) -> dict:
        with self._lock:
            avg = self._latency_sum / self._latency_n * 1000 if self._latency_n else 0.0
            return {
                "predictions_total": self._counters.get("predict_total", 0),
                "batch_requests_total": self._counters.get("batch_total", 0),
                "errors_total": self._counters.get("errors_total", 0),
                "avg_latency_ms": round(avg, 2),
                "note": "Учебный формат; в проде — Prometheus /metrics",
            }


metrics = Metrics()
