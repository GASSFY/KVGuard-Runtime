"""T19 thread-safe worker bridge: network threads enqueue commands; single worker owns engine."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.executor import FakeExecutor
from runtime_work.kvguard.metrics import MetricsRegistry
from runtime_work.kvguard.scheduler import FIFOPlanner
from runtime_work.kvguard.serve.protocol import ByteTokenizer, IncrementalDecoder
from runtime_work.bench.faults import InjectedFault


class BridgeError(Exception):
    def __init__(self, status: int, message: str, code: str = "bridge_error"):
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.code = code


@dataclass
class RequestHandle:
    id: str
    prompt_tokens: int
    max_tokens: int
    out_q: queue.Queue
    engine_id: str
    created_ns: int
    prompt_fixture: str = "serve"
    done: bool = False
    delivered: int = 0
    cancel_requested: bool = False
    cancel_reason: str | None = None
    slow_consumer: bool = False
    finish_reason: str | None = None
    blocked_since: float | None = None
    decoder: IncrementalDecoder = field(default_factory=IncrementalDecoder)
    emitted_text_chars: int = 0
    first_token_wall_ns: int | None = None
    pending_delta: str = ""
    end_queued: bool = False


class WorkerBridge:
    def __init__(self, *, model_name: str, max_context: int = 8192,
                 queue_limit: int = 8, output_queue_size: int = 4,
                 slow_timeout_s: float = 0.25, max_slots: int | None = None,
                 tokenizer=None, failpoints=None, backend="fake"):
        if backend not in ("fake", "tiny-packed"):
            raise ValueError("unknown backend")
        self.backend = backend
        self.packed = None
        if backend == "tiny-packed":
            if model_name != backend or not 32 <= max_context <= 8192 or not 1 <= queue_limit <= 16:
                raise ValueError("tiny-packed requires its own name, context 32..8192 and queue 1..16")
        self.failpoints = failpoints
        self.metrics = MetricsRegistry()
        self.injected_faults: list[str] = []
        self.unhealthy_reason: str | None = None
        self.model_name = model_name
        self.max_context = int(max_context)
        self.queue_limit = int(queue_limit)
        self.output_queue_size = int(output_queue_size)
        self.slow_timeout_s = float(slow_timeout_s)
        self.tokenizer = tokenizer or ByteTokenizer()
        self.max_slots = max_slots if max_slots is not None else max(queue_limit, 1)
        self._lock = threading.RLock()
        self._inbox: queue.Queue = queue.Queue()
        self.handles: dict[str, RequestHandle] = {}
        self.state = "created"  # created/running/stopping/stopped/unhealthy
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._counter = 0
        self._engine: Engine | None = None
        self._executor: FakeExecutor | None = None
        self.counters = {
            "accepted": 0, "completed": 0, "failed": 0, "cancelled": 0,
            "rejected": 0, "queue_full": 0, "slow_consumer": 0, "disconnected": 0,
        }
        self.stop_drain_timeout_s = 90.0 if backend == "tiny-packed" else 2.0

    # ---------------- lifecycle ----------------
    def start(self) -> None:
        with self._lock:
            if self.state == "running":
                return
            if self.state in ("stopping", "stopped", "unhealthy"):
                raise BridgeError(503, "worker unavailable", "worker_unavailable")
            self.state = "running"
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._worker_loop, name="kvguard-worker",
                                            daemon=True)
            self._thread.start()
        if not self._ready_event.wait(timeout=self.stop_drain_timeout_s + 5) or not self.is_available():
            self._stop_event.set()
            raise BridgeError(503, "worker initialization failed", "worker_unavailable")

    def is_available(self) -> bool:
        return self.state == "running"

    def mark_unhealthy(self, reason: str) -> None:
        """Fatal worker error: stop admission permanently, never assume context recovery."""
        with self._lock:
            self.state = "unhealthy"
            self.unhealthy_reason = str(reason)

    def shutdown(self, timeout: float | None = None) -> dict:
        timeout = self.stop_drain_timeout_s if timeout is None else float(timeout)
        with self._lock:
            if self.state in ("created", "stopped"):
                self.state = "stopped"
                return self.summary()
            self.state = "stopping"
        self._stop_event.set()
        self._inbox.put(("shutdown", None))
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self.state = "unhealthy"
            elif self.state != "unhealthy":
                self.state = "stopped"
        return self.summary()

    # ---------------- client-facing commands ----------------
    def submit(self, request_id: str, *, prompt_tokens: int, max_tokens: int,
               stream: bool = False, prompt_fixture: str | None = None, input_ids: bytes | None = None) -> RequestHandle:
        if self.backend == "tiny-packed" and (not input_ids or len(input_ids) != prompt_tokens
                or prompt_tokens < 32 or prompt_tokens + max_tokens > self.max_context):
            raise BridgeError(422, "tiny-packed requires at least 32 prompt bytes within context")
        with self._lock:
            if self.state != "running":
                self.counters["rejected"] += 1
                self.metrics.inc("kvguard_requests_total", event="rejected", reason="error")
                raise BridgeError(503, "worker unavailable", "worker_unavailable")
            active = sum(1 for h in self.handles.values() if not h.done)
            if active >= self.queue_limit:
                self.counters["queue_full"] += 1
                self.counters["rejected"] += 1
                self.metrics.inc("kvguard_requests_total", event="rejected", reason="queue_full")
                raise BridgeError(429, "server queue full", "queue_full")
            if request_id in self.handles:
                raise BridgeError(400, "duplicate request id", "duplicate_id")
            handle = RequestHandle(
                id=request_id,
                prompt_tokens=int(prompt_tokens),
                max_tokens=int(max_tokens),
                out_q=queue.Queue(maxsize=self.output_queue_size),
                engine_id=f"req-{request_id}",
                created_ns=time.monotonic_ns(),
                prompt_fixture=prompt_fixture or f"serve:{prompt_tokens}",
            )
            self.handles[request_id] = handle
            self.counters["accepted"] += 1
            self.metrics.inc("kvguard_requests_total", event="received")
        self._inbox.put(("submit", (handle, input_ids)))
        return handle

    def record_stale_callback(self, count: int = 1) -> None:
        self.counters["stale_callback"] = self.counters.get("stale_callback", 0) + int(count)
        for _ in range(int(count)):
            self.metrics.inc("kvguard_stale_callbacks_total", event="stale_callback")

    def cancel(self, request_id: str, reason: str = "user_cancel") -> bool:
        """Idempotent termination entry for explicit cancel/disconnect/slow consumer."""
        with self._lock:
            handle = self.handles.get(request_id)
            if handle is None:
                self.metrics.inc("kvguard_requests_total", event="duplicate_cancel",
                                 reason="duplicate_cancel")
                return False
            if handle.done:
                self.metrics.inc("kvguard_requests_total", event="duplicate_cancel",
                                 reason="duplicate_cancel")
                return False
            if not handle.cancel_requested:
                handle.cancel_requested = True
                handle.cancel_reason = reason
                if reason == "disconnect":
                    self.counters["disconnected"] += 1
                self._inbox.put(("cancel", (request_id, reason)))
            return True

    # ---------------- worker loop ----------------
    def _worker_loop(self) -> None:
        try:
            self._run_worker()
        except Exception as exc:
            self.mark_unhealthy(f"{type(exc).__name__}: {exc}")
            self._ready_event.set()
            raise

    def _run_worker(self):
        demand_fn = None
        if self.backend == "tiny-packed":
            from runtime_work.kvguard.tiny_packed import PackedModel, PackedExecutor
            from runtime_work.kvguard.scheduler import AwarePlanner
            self.packed = PackedModel(pages=self.queue_limit * (self.max_context // 128 + 1))
            self._executor = PackedExecutor(self.packed)
            from runtime_work.kvguard.packed_budget import budgets
            import torch
            admission, demand_fn = budgets(self.packed, torch.cuda.mem_get_info()[0]//2)
            planner = AwarePlanner(admission=admission)
        else:
            self._executor = FakeExecutor()
            planner = FIFOPlanner(max_refresh_inflight=1)
        # Deterministic greedy text depends on prompt fixture, not on request_id/timing.
        from runtime_work.kvguard.engine import trajectory_token
        self._engine = Engine(
            self._executor, scheduler=planner, run_id="serve", demand_fn=demand_fn,
            max_slots=self.max_slots, max_active_requests=self.max_slots,
            trajectory_fn=lambda rid, index, fixture: trajectory_token(fixture, index),
        )
        engine = self._engine
        if self.packed is not None:
            self.packed.engine = engine
        executor = self._executor
        now_ns = 0
        self._ready_event.set()
        while not self._stop_event.is_set():
            if self.packed is not None:
                now_ns = time.monotonic_ns()
            self._drain_inbox(now_ns)
            progressed = self._tick_engine(now_ns)
            if progressed:
                nxt = executor.next_event_time()
                if nxt is not None and nxt > now_ns:
                    now_ns = nxt
            else:
                nxt = executor.next_event_time()
                if nxt is not None and nxt > now_ns:
                    now_ns = nxt
                else:
                    time.sleep(0.001)
            self._deliver_outputs()
        # shutdown drain: cancel remaining, wait events, finalize handles
        if self.failpoints is not None:
            try:
                self.failpoints.hit("before_worker_shutdown")
            except InjectedFault as exc:
                self.injected_faults.append(str(exc))
        self._shutdown_drain()
        if self.packed is not None:
            self.packed.pool.stream.synchronize()
            self.packed.pool.reap()
            if self.packed.caches or len(self.packed.pool.free) != self.packed.pool.capacity:
                raise RuntimeError("packed worker leaked pages during shutdown")
        self._ready_event.set()

    def _drain_inbox(self, now_ns: int) -> None:
        while True:
            try:
                kind, payload = self._inbox.get_nowait()
            except queue.Empty:
                return
            if kind == "submit":
                handle, ids = payload
                if self.packed is not None:
                    self.packed.inputs[handle.engine_id] = list(ids)
                engine_prompt = max(32, handle.prompt_tokens)
                try:
                    self._engine.add(handle.engine_id, prompt_fixture=handle.prompt_fixture,
                                     prompt_len=engine_prompt, max_new=handle.max_tokens,
                                     arrival_ns=now_ns)
                except Exception as exc:
                    if self.packed is not None:
                        self.packed.inputs.pop(handle.engine_id,None)
                    with self._lock:
                        handle.done = True
                        handle.finish_reason = "error"
                        self.counters["failed"] += 1
                    self._safe_put(handle, ("end", "error"))
            elif kind == "cancel":
                rid, reason = payload
                handle = self.handles.get(rid)
                if handle is not None and handle.engine_id in self._engine.requests:
                    self._engine.abort(handle.engine_id, reason)
            elif kind == "shutdown":
                for handle in list(self.handles.values()):
                    if not handle.done:
                        handle.cancel_requested = True
                        handle.cancel_reason = handle.cancel_reason or "shutdown"
                        if handle.engine_id in self._engine.requests:
                            self._engine.abort(handle.engine_id, "shutdown")

    def _tick_engine(self, now_ns: int) -> bool:
        result = self._engine.tick(now_ns=now_ns, budget={
            "max_actions": max(self.max_slots, 4),
            "max_active_requests": self.max_slots,
        })
        return any(result[k] for k in ("received", "completed", "cancelled", "admitted", "submitted"))

    def _finish_reason_for(self, handle: RequestHandle) -> str:
        if handle.cancel_requested:
            reason = handle.cancel_reason or "cancelled"
            if reason == "shutdown":
                return "shutdown"
            if reason in ("error", "output_error"):
                return "error"
            if handle.slow_consumer or reason == "slow_consumer":
                return "slow_consumer"
            return "cancelled"
        if handle.slow_consumer:
            return "slow_consumer"
        req = self._engine.requests.get(handle.engine_id)
        if req is None:
            return "error"
        if req.phase == "RELEASED" and req.emitted >= req.max_new and req.final_reason == "max_new":
            return "length"
        if req.final_reason not in (None, "max_new"):
            return "error"
        return "cancelled"

    def _safe_put(self, handle: RequestHandle, item) -> bool:
        try:
            handle.out_q.put_nowait(item)
            return True
        except queue.Full:
            if handle.blocked_since is None:
                handle.blocked_since = time.monotonic()
            else:
                if time.monotonic() - handle.blocked_since > self.slow_timeout_s:
                    handle.slow_consumer = True
                    handle.cancel_requested = True
                    handle.cancel_reason = handle.cancel_reason or "slow_consumer"
                    if handle.engine_id in self._engine.requests:
                        self._engine.abort(handle.engine_id, "slow_consumer")
            return False

    def _deliver_outputs(self) -> None:
        with self._lock:
            handles = list(self.handles.values())
        for handle in handles:
            if handle.done:
                continue
            req = self._engine.requests.get(handle.engine_id)
            if req is None:
                continue
            outputs = self._engine.request_outputs(handle.engine_id)
            blocked = False
            if handle.slow_consumer:
                handle.pending_delta = ""
                handle.delivered = len(outputs)
                if req.phase == "RELEASED":
                    self._finalize_handle(handle, req)
                continue
            if handle.pending_delta:
                if not self._safe_put(handle, ("delta", handle.pending_delta)):
                    self._handle_slow_timeout(handle)
                    blocked = True
                else:
                    handle.blocked_since = None
                    handle.emitted_text_chars += len(handle.pending_delta)
                    handle.pending_delta = ""
            if blocked:
                continue
            while handle.delivered < len(outputs):
                tid = outputs[handle.delivered]
                chunk_bytes = self.tokenizer.token_to_bytes(tid)
                delta = handle.decoder.feed(chunk_bytes)
                handle.delivered += 1
                if not delta:
                    continue
                if self.failpoints is not None:
                    try:
                        self.failpoints.hit("output_send_interrupt", handle.id)
                    except InjectedFault as exc:
                        self.injected_faults.append(str(exc))
                        handle.cancel_requested = True
                        handle.cancel_reason = "output_error"
                        handle.pending_delta = ""
                        if handle.engine_id in self._engine.requests:
                            self._engine.abort(handle.engine_id, "output_error")
                        blocked = True
                        break
                # Only non-empty text can become a first token.
                if handle.first_token_wall_ns is None:
                    handle.first_token_wall_ns = time.monotonic_ns()
                    self.metrics.observe(
                        "kvguard_ttft_seconds",
                        max(0, handle.first_token_wall_ns - handle.created_ns) / 1e9,
                    )
                else:
                    prev = getattr(handle, "last_token_wall_ns", handle.first_token_wall_ns)
                    self.metrics.observe("kvguard_itl_seconds",
                                         max(0, time.monotonic_ns() - prev) / 1e9)
                handle.last_token_wall_ns = time.monotonic_ns()
                if not self._safe_put(handle, ("delta", delta)):
                    handle.pending_delta = delta
                    self._handle_slow_timeout(handle)
                    blocked = True
                    break
                handle.blocked_since = None
                handle.emitted_text_chars += len(delta)
            if blocked:
                continue
            if req.phase == "RELEASED" and handle.delivered >= len(outputs):
                self._finalize_handle(handle, req)

    def _handle_slow_timeout(self, handle: RequestHandle) -> None:
        if handle.blocked_since is None:
            handle.blocked_since = time.monotonic()
            return
        if time.monotonic() - handle.blocked_since > self.slow_timeout_s:
            handle.slow_consumer = True
            handle.cancel_requested = True
            handle.cancel_reason = handle.cancel_reason or "slow_consumer"
            if handle.engine_id in self._engine.requests:
                self._engine.abort(handle.engine_id, "slow_consumer")

    def _finalize_handle(self, handle: RequestHandle, req) -> None:
        if self.packed is not None:
            self.packed.inputs.pop(handle.engine_id,None)
        if handle.end_queued:
            return
        reason = self._finish_reason_for(handle)
        try:
            handle.out_q.put_nowait(("end", reason))
        except queue.Full:
            if handle.blocked_since is None:
                handle.blocked_since = time.monotonic()
                return
            if handle.slow_consumer or time.monotonic() - handle.blocked_since > self.slow_timeout_s:
                # Abandoned consumer: mark finished so resources can be reclaimed.
                handle.slow_consumer = True
                handle.cancel_requested = True
                handle.cancel_reason = handle.cancel_reason or "slow_consumer"
                final_reason = self._finish_reason_for(handle)
                handle.finish_reason = final_reason
                handle.end_queued = True
                handle.done = True
                if final_reason == "slow_consumer":
                    self.counters["slow_consumer"] += 1
                    self.metrics.inc("kvguard_requests_total", event="slow_consumer",
                                     reason="slow_consumer")
                elif final_reason in ("shutdown", "cancelled"):
                    self.counters["cancelled"] += 1
                    self.metrics.inc("kvguard_requests_total", event="cancelled",
                                     reason="shutdown" if final_reason == "shutdown" else "cancelled")
                else:
                    self.counters["failed"] += 1
                    self.metrics.inc("kvguard_requests_total", event="failed", reason="error")
            return
        handle.finish_reason = reason
        handle.end_queued = True
        handle.done = True
        if reason == "length":
            self.counters["completed"] += 1
            self.metrics.inc("kvguard_requests_total", event="completed")
        elif reason == "slow_consumer":
            self.counters["slow_consumer"] += 1
            self.metrics.inc("kvguard_requests_total", event="slow_consumer",
                             reason="slow_consumer")
        elif reason in ("cancelled", "shutdown"):
            self.counters["cancelled"] += 1
            self.metrics.inc("kvguard_requests_total", event="cancelled",
                             reason="shutdown" if reason == "shutdown" else "cancelled")
        else:
            self.counters["failed"] += 1
            self.metrics.inc("kvguard_requests_total", event="failed", reason="error")

    def _shutdown_drain(self) -> None:
        deadline = time.monotonic() + self.stop_drain_timeout_s
        now = self._engine._now_ns
        while time.monotonic() < deadline:
            if self.packed is not None:
                now = time.monotonic_ns()
            self._drain_inbox(now)
            progressed = self._tick_engine(now)
            for handle in list(self.handles.values()):
                if handle.done or not handle.cancel_requested:
                    continue
                req = self._engine.requests.get(handle.engine_id)
                if req is not None and req.phase not in ("RELEASED", "FINISHING", "CANCELLING", "FAILED"):
                    self._engine.abort(handle.engine_id, handle.cancel_reason or "shutdown")
            self._deliver_outputs()
            if all(h.done for h in list(self.handles.values())) and not self._engine._has_unfinished():
                break
            nxt = self._executor.next_event_time() if self._executor is not None else None
            if nxt is not None and nxt > now:
                now = nxt
            elif not progressed:
                time.sleep(0.001)
        for handle in list(self.handles.values()):
            if not handle.done:
                handle.done = True
                handle.finish_reason = handle.finish_reason or "shutdown"
                if handle.out_q.empty():
                    self._safe_put(handle, ("end", handle.finish_reason))

    # ---------------- metrics / checks ----------------
    def summary(self) -> dict:
        with self._lock:
            active = sum(1 for h in self.handles.values() if not h.done)
            pending_events = self._executor.pending_count() if self._executor is not None else 0
            return {
                "state": self.state,
                "active_requests": active,
                "pending_events": pending_events,
                "handles": len(self.handles),
                "counters": dict(self.counters),
                "slots_capacity": self.max_slots,
                "slots_occupied": self._engine.slots.occupied() if self._engine is not None else 0,
            }

    def prometheus_text(self) -> str:
        summary = self.summary()
        self.metrics.set_gauge("kvguard_active_requests", summary["active_requests"])
        self.metrics.set_gauge("kvguard_actual_batch", summary["active_requests"])
        self.metrics.set_gauge("kvguard_staging_bytes", 0)
        self.metrics.set_gauge("kvguard_workspace_bytes", 0)
        return self.metrics.prometheus_text()
