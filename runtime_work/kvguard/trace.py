"""T04 timeline recorder: CPU monotonic ns events plus batched GPU event timings."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

PHASES = (
    "arrival",
    "admit",
    "prefill",
    "decode",
    "seal",
    "map",
    "pack_group",
    "commit",
    "free",
    "finish",
)
MODES = ("diagnostic", "throughput")


def _non_empty(name: str, value) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass
class TraceEvent:
    run: str
    request: str
    slot: int
    generation: int
    step: int
    L: int
    phase: str
    stream: str
    monotonic_ns: int
    pair_id: str | int | None = None
    bytes_delta: int = 0
    gpu_ms: float | None = None
    action_kind: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class GpuEventBatch:
    """Collects (start_event, end_event) pairs; elapsed_time is read only in flush()."""

    def __init__(self):
        self._pending: list[tuple[dict, object, object]] = []

    def add(self, meta: dict, start_event, end_event) -> None:
        if start_event is None or end_event is None:
            raise ValueError("start_event and end_event are required")
        self._pending.append((dict(meta), start_event, end_event))

    def flush(self) -> list[dict]:
        rows = []
        for meta, start, end in self._pending:
            gpu_ms = float(end.elapsed_time(start))
            rows.append({**meta, "gpu_ms": gpu_ms})
        self._pending.clear()
        return rows


class TraceRecorder:
    def __init__(self, run: str, *, mode: str = "diagnostic",
                 clock_ns=time.perf_counter_ns, gpu_sync=None):
        self.run = _non_empty("run", run)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self._clock_ns = clock_ns
        self._gpu_sync = gpu_sync
        self.events: list[TraceEvent] = []
        self.gpu_batch = GpuEventBatch()
        self.sync_overhead_ns = 0
        self.sync_calls = 0

    def diagnostic_sync(self) -> None:
        if self.mode != "diagnostic":
            raise RuntimeError("per-segment diagnostic sync is forbidden in throughput mode")
        if self._gpu_sync is None:
            return
        start = self._clock_ns()
        self._gpu_sync()
        self.sync_overhead_ns += self._clock_ns() - start
        self.sync_calls += 1

    def boundary_sync(self) -> None:
        """Only allowed at measurement boundaries; never per token in throughput mode."""
        if self._gpu_sync is None:
            return
        start = self._clock_ns()
        self._gpu_sync()
        self.sync_overhead_ns += self._clock_ns() - start
        self.sync_calls += 1

    def record(
        self,
        *,
        request: str,
        phase: str,
        slot: int = -1,
        generation: int = -1,
        step: int = 0,
        L: int = 0,
        stream: str = "cpu",
        pair_id: str | int | None = None,
        bytes_delta: int = 0,
        action_kind: str | None = None,
    ) -> TraceEvent:
        _non_empty("request", request)
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}; allowed {PHASES}")
        event = TraceEvent(
            run=self.run,
            request=request,
            slot=int(slot),
            generation=int(generation),
            step=int(step),
            L=int(L),
            phase=phase,
            stream=_non_empty("stream", stream),
            monotonic_ns=int(self._clock_ns()),
            pair_id=pair_id,
            bytes_delta=int(bytes_delta),
            gpu_ms=None,
            action_kind=action_kind,
        )
        self.events.append(event)
        return event

    def add_gpu_pair(self, meta: dict, start_event, end_event) -> None:
        if "gpu_ms" in meta:
            raise ValueError("gpu_ms must not be supplied before flush")
        self.gpu_batch.add(meta, start_event, end_event)

    def flush_gpu_events(self) -> list[dict]:
        rows = self.gpu_batch.flush()
        # GPU timings are stored in separate rows; CPU monotonic_ns is never modified.
        for row in rows:
            self.events.append(
                TraceEvent(
                    run=self.run,
                    request=row.get("request", "gpu"),
                    slot=int(row.get("slot", -1)),
                    generation=int(row.get("generation", -1)),
                    step=int(row.get("step", 0)),
                    L=int(row.get("L", 0)),
                    phase=row.get("phase", "decode"),
                    stream=row.get("stream", "cuda"),
                    monotonic_ns=int(self._clock_ns()),
                    pair_id=row.get("pair_id"),
                    bytes_delta=int(row.get("bytes_delta", 0)),
                    gpu_ms=row["gpu_ms"],
                )
            )
        return rows

    def write_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        tmp.replace(path)
        return path

    @staticmethod
    def load_jsonl(path: str | Path) -> list[dict]:
        rows = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
