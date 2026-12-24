"""T20 metrics registry: bounded-label counters/gauges/histograms and accounting checks."""
from __future__ import annotations

import math

COUNTER_NAMES = {
    "kvguard_requests_total",
    "kvguard_stale_callbacks_total",
    "kvguard_failpoint_hits_total",
    "kvguard_disconnects_total",
}
GAUGE_NAMES = {
    "kvguard_active_requests",
    "kvguard_requests_state",
    "kvguard_pool_bytes",
    "kvguard_staging_bytes",
    "kvguard_workspace_bytes",
    "kvguard_actual_batch",
}
HISTOGRAM_NAMES = {
    "kvguard_ttft_seconds",
    "kvguard_itl_seconds",
    "kvguard_refresh_wait_seconds",
    "kvguard_refresh_duration_seconds",
    "kvguard_step_seconds",
}
ALLOWED_LABELS = {
    "event": {"received", "completed", "failed", "cancelled", "rejected",
              "stale_callback", "slow_consumer", "duplicate_cancel"},
    "state": {"WAITING", "PREFILLING", "CALIBRATING", "REFRESH_READY", "REFRESHING",
              "PACKED", "FINISHING", "CANCELLING", "FAILED", "RELEASED"},
    "pool": {"vc", "kc", "km", "vm", "mask", "staging_k", "staging", "workspace", "graph"},
    "kind": {"PREFILL", "DECODE", "REFRESH_GROUP", "RELEASE"},
    "stage": {"prefill", "decode", "refresh_wait", "refresh_duration", "step"},
    "mode": {"simulated", "diagnostic", "throughput", "loadtest"},
    "reason": {"queue_full", "too_large", "wait_timeout", "cancelled", "slow_consumer",
               "shutdown", "error", "timeout", "max_wait", "memory_insufficient",
               "duplicate_cancel", "disconnect", "failpoint"},
}
DEFAULT_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class AccountingError(AssertionError):
    pass


def _label_key(labels: dict) -> str:
    if not labels:
        return ""
    parts = []
    for key in sorted(labels):
        value = str(labels[key]).replace('"', '\\"')
        parts.append(f'{key}="{value}"')
    return "{" + ",".join(parts) + "}"


class MetricsRegistry:
    def __init__(self, *, enabled: bool = True, buckets=DEFAULT_BUCKETS):
        self.enabled = bool(enabled)
        self.buckets = tuple(float(b) for b in buckets)
        self._counters: dict[tuple[str, tuple], float] = {}
        self._gauges: dict[tuple[str, tuple], float] = {}
        self._histograms: dict[tuple[str, tuple], dict] = {}
        self.dropped = 0

    def _validate(self, name: str, labels: dict, allowed_names: set) -> tuple:
        if name not in allowed_names:
            raise ValueError(f"unknown metric name {name!r}")
        for key in labels:
            if key == "request_id":
                raise ValueError("request_id is forbidden as a metric label; keep it only in trace")
            if key not in ALLOWED_LABELS:
                raise ValueError(f"label {key!r} is not a finite enum label")
            if str(labels[key]) not in ALLOWED_LABELS[key]:
                raise ValueError(f"label {key}={labels[key]!r} not in finite enum {sorted(ALLOWED_LABELS[key])}")
        return tuple(sorted((k, str(v)) for k, v in labels.items()))

    def inc(self, name: str, amount: int | float = 1, **labels) -> None:
        key = (name, self._validate(name, labels, COUNTER_NAMES))
        if not self.enabled:
            self.dropped += 1
            return
        self._counters[key] = self._counters.get(key, 0) + amount

    def set_gauge(self, name: str, value: int | float, **labels) -> None:
        key = (name, self._validate(name, labels, GAUGE_NAMES))
        if not self.enabled:
            self.dropped += 1
            return
        self._gauges[key] = float(value)

    def observe(self, name: str, seconds: float, **labels) -> None:
        key = (name, self._validate(name, labels, HISTOGRAM_NAMES))
        if seconds < 0 or math.isnan(seconds):
            raise ValueError("observation must be non-negative seconds")
        if not self.enabled:
            self.dropped += 1
            return
        entry = self._histograms.setdefault(key, {
            "count": 0, "sum": 0.0,
            "buckets": [0] * (len(self.buckets) + 1),
        })
        entry["count"] += 1
        entry["sum"] += float(seconds)
        placed = False
        for i, edge in enumerate(self.buckets):
            if seconds <= edge:
                entry["buckets"][i] += 1
                placed = True
                break
        if not placed:
            entry["buckets"][-1] += 1

    def counter_value(self, name: str, **labels) -> float:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        return self._counters.get(key, 0)

    def gauge_value(self, name: str, **labels) -> float | None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        return self._gauges.get(key)

    def histogram_values(self, name: str, **labels) -> dict | None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        return self._histograms.get(key)

    def snapshot(self) -> dict:
        return {
            "enabled": self.enabled,
            "dropped": self.dropped,
            "counters": {
                name + _label_key(dict(labels)): value
                for (name, labels), value in sorted(self._counters.items())
            },
            "gauges": {
                name + _label_key(dict(labels)): value
                for (name, labels), value in sorted(self._gauges.items())
            },
            "histograms": {
                name + _label_key(dict(labels)): {
                    "count": entry["count"],
                    "sum": entry["sum"],
                    "buckets": list(entry["buckets"]),
                }
                for (name, labels), entry in sorted(self._histograms.items())
            },
        }

    def prometheus_text(self) -> str:
        lines = []
        for name in sorted({key[0] for key in self._counters}):
            lines.append(f"# TYPE {name} counter")
        for (name, labels), value in sorted(self._counters.items()):
            lines.append(f"{name}{_label_key(dict(labels))} {value:g}")
        for name in sorted({key[0] for key in self._gauges}):
            lines.append(f"# TYPE {name} gauge")
        for (name, labels), value in sorted(self._gauges.items()):
            lines.append(f"{name}{_label_key(dict(labels))} {value:g}")
        for name in sorted({key[0] for key in self._histograms}):
            lines.append(f"# TYPE {name} histogram")
        for (name, labels), entry in sorted(self._histograms.items()):
            labels_dict = dict(labels)
            cumulative = 0
            for i, edge in enumerate(self.buckets):
                cumulative += entry["buckets"][i]
                le = labels_dict | {"le": f"{edge:g}"}
                lines.append(f"{name}_bucket{_label_key(le)} {cumulative}")
            cumulative += entry["buckets"][-1]
            le = labels_dict | {"le": "+Inf"}
            lines.append(f"{name}_bucket{_label_key(le)} {cumulative}")
            lines.append(f"{name}_sum{_label_key(labels_dict)} {entry['sum']:g}")
            lines.append(f"{name}_count{_label_key(labels_dict)} {entry['count']}")
        return "\n".join(lines) + ("\n" if lines else "")


def verify_request_accounting(metrics: MetricsRegistry, inflight: int) -> None:
    received = metrics.counter_value("kvguard_requests_total", event="received")
    completed = metrics.counter_value("kvguard_requests_total", event="completed")
    failed = metrics.counter_value("kvguard_requests_total", event="failed")
    cancelled = metrics.counter_value("kvguard_requests_total", event="cancelled")
    slow = metrics.counter_value("kvguard_requests_total", event="slow_consumer")
    if received != completed + failed + cancelled + slow + inflight:
        raise AccountingError(
            f"accepted={received} != completed={completed}+failed={failed}"
            f"+cancelled={cancelled}+slow={slow}+inflight={inflight}"
        )
    if inflight < 0:
        raise AccountingError("inflight must be non-negative")


def verify_end_state(metrics: MetricsRegistry, *, inflight: int, retiring_slots: int,
                     pool_current: dict, pool_baseline: dict) -> None:
    verify_request_accounting(metrics, inflight)
    if inflight != 0:
        raise AccountingError(f"inflight after drain must be 0, got {inflight}")
    if retiring_slots != 0:
        raise AccountingError(f"retiring slots after drain must be 0, got {retiring_slots}")
    for name, baseline in pool_baseline.items():
        if pool_current.get(name) != baseline:
            raise AccountingError(
                f"pool {name} not back to baseline: {pool_current.get(name)} != {baseline}"
            )
