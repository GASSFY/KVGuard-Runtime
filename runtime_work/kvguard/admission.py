"""T14 pool accounting, safe admission and refresh-path reservation simulation."""
from __future__ import annotations

from dataclasses import dataclass, field


class BudgetError(RuntimeError):
    pass


class TooLargeError(RuntimeError):
    pass


@dataclass
class PoolBudget:
    name: str
    total_bytes: int
    active: int = 0
    inflight: int = 0
    retiring: int = 0
    reserved: int = 0
    # Preallocated pools are counted once globally; not re-added per active block.

    def __post_init__(self):
        if self.total_bytes < 0:
            raise ValueError("total_bytes must be >= 0")
        for field_name in ("active", "inflight", "retiring", "reserved"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")
        if self.used > self.total_bytes:
            raise ValueError("initial usage exceeds total capacity")

    @property
    def used(self) -> int:
        return self.active + self.inflight + self.retiring + self.reserved

    @property
    def free_now(self) -> int:
        return self.total_bytes - self.used

    def reserve(self, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError("negative reservation")
        if nbytes > self.free_now:
            raise BudgetError(f"{self.name}: need {nbytes} reserved, free_now={self.free_now}")
        self.reserved += nbytes

    def unreserve(self, nbytes: int) -> None:
        if nbytes < 0 or nbytes > self.reserved:
            raise BudgetError(f"{self.name}: cannot unreserve {nbytes}")
        self.reserved -= nbytes

    def submit(self, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError("negative submit")
        if nbytes <= self.reserved:
            self.reserved -= nbytes
        elif nbytes > self.free_now:
            raise BudgetError(f"{self.name}: cannot submit {nbytes}, free_now={self.free_now}")
        self.inflight += nbytes

    def complete(self, nbytes: int, *, retire: bool = False) -> None:
        if nbytes < 0 or nbytes > self.inflight:
            raise BudgetError(f"{self.name}: invalid completion {nbytes}")
        self.inflight -= nbytes
        if retire:
            self.retiring += nbytes
        else:
            self.active += nbytes

    def finish_retire(self, nbytes: int) -> None:
        if nbytes < 0 or nbytes > self.retiring:
            raise BudgetError(f"{self.name}: invalid retire completion {nbytes}")
        self.retiring -= nbytes

    def release_active(self, nbytes: int) -> None:
        if nbytes < 0 or nbytes > self.active:
            raise BudgetError(f"{self.name}: invalid release {nbytes}")
        self.active -= nbytes

    def snapshot(self) -> dict:
        return {
            "name": self.name,
            "total": self.total_bytes,
            "active": self.active,
            "inflight": self.inflight,
            "retiring": self.retiring,
            "reserved": self.reserved,
            "free_now": self.free_now,
        }

    def check_invariants(self) -> None:
        if self.used > self.total_bytes:
            raise AssertionError(f"{self.name}: oversubscribed {self.used}>{self.total_bytes}")
        if min(self.active, self.inflight, self.retiring, self.reserved) < 0:
            raise AssertionError(f"{self.name}: negative bucket")


@dataclass
class RequestDemand:
    pools: dict[str, int] = field(default_factory=dict)
    workspace_bytes: int = 0


class MemoryAdmission:
    def __init__(self, pools: dict[str, PoolBudget], workspace_total: int = 0,
                 *, max_wait_rounds: int = 8):
        self.pools = pools
        self.workspace_total = int(workspace_total)
        self.workspace_used = 0
        self.max_wait_rounds = int(max_wait_rounds)
        self.wait_rounds: dict[str, int] = {}
        self.rejected: dict[str, str] = {}
        self.last_diagnostic: dict | None = None

    @property
    def workspace_free(self) -> int:
        return self.workspace_total - self.workspace_used

    def _check_pool_names(self, demand: RequestDemand) -> None:
        for name in demand.pools:
            if name not in self.pools:
                raise KeyError(f"unknown pool {name!r}")

    def empty_system_can_serve(self, demand: RequestDemand) -> bool:
        self._check_pool_names(demand)
        if demand.workspace_bytes > self.workspace_total:
            return False
        for name, nbytes in demand.pools.items():
            if nbytes < 0 or nbytes > self.pools[name].total_bytes:
                return False
        return True

    def can_serve_now(self, demand: RequestDemand) -> bool:
        self._check_pool_names(demand)
        if demand.workspace_bytes > self.workspace_free:
            return False
        for name, nbytes in demand.pools.items():
            if nbytes < 0 or nbytes > self.pools[name].free_now:
                return False
        return True

    def admit_request(self, rid: str, demand: RequestDemand) -> tuple[bool, str]:
        """Return (accepted, status) where status is admitted/too_large/wait/rejected."""
        if not self.empty_system_can_serve(demand):
            self.rejected[rid] = "too_large"
            return False, "too_large"
        if self.can_serve_now(demand):
            for name, nbytes in demand.pools.items():
                self.pools[name].reserve(nbytes)
            self.workspace_used += demand.workspace_bytes
            self.wait_rounds.pop(rid, None)
            return True, "admitted"
        waited = self.wait_rounds.get(rid, 0) + 1
        self.wait_rounds[rid] = waited
        if waited > self.max_wait_rounds:
            self.rejected[rid] = "wait_timeout"
            return False, "rejected_wait_timeout"
        return False, "wait"

    def commit_admitted(self, rid: str, demand: RequestDemand) -> None:
        for name, nbytes in demand.pools.items():
            self.pools[name].submit(nbytes)
        self.workspace_used = max(0, self.workspace_used - demand.workspace_bytes)

    def release_admitted(self, rid: str, demand: RequestDemand, *, retire: bool = False) -> None:
        for name, nbytes in demand.pools.items():
            self.pools[name].complete(nbytes, retire=retire)

    def reserve_action(self, demand: RequestDemand) -> dict[str, int]:
        """Reserve action target bytes across pools + workspace; all-or-nothing."""
        self._check_pool_names(demand)
        if demand.workspace_bytes > self.workspace_free:
            raise BudgetError("workspace insufficient")
        for name, nbytes in demand.pools.items():
            if nbytes > self.pools[name].free_now:
                raise BudgetError(f"{name}: insufficient free_now")
        for name, nbytes in demand.pools.items():
            self.pools[name].reserve(nbytes)
        self.workspace_used += demand.workspace_bytes
        return {name: self.pools[name].free_now for name in demand.pools}

    def simulate_refresh_path(self, group_demand: RequestDemand, *,
                              source_pool: str, source_releasable: int,
                              workspace_bytes: int = 0) -> dict:
        """Reserve targets + workspace first, then complete and return source to its own pool.

        Does not treat freed BF16 slots as another pool's K slots.
        """
        self._check_pool_names(group_demand)
        if source_pool not in self.pools:
            raise KeyError(f"unknown source pool {source_pool!r}")
        before = {name: pool.free_now for name, pool in self.pools.items()}
        before_ws = self.workspace_free
        for name, nbytes in group_demand.pools.items():
            if nbytes > before[name]:
                return {"ok": False, "reason": f"insufficient:{name}", "before": before,
                        "before_workspace": before_ws}
        if workspace_bytes > before_ws or group_demand.workspace_bytes > before_ws - workspace_bytes:
            return {"ok": False, "reason": "insufficient:workspace", "before": before,
                    "before_workspace": before_ws}
        # Simulate allocation then completion without mutating persistent state:
        after = {}
        for name, pool in self.pools.items():
            free = before[name]
            free -= group_demand.pools.get(name, 0)
            if name == source_pool:
                free += source_releasable
            after[name] = free
        workspace_after = before_ws - group_demand.workspace_bytes - workspace_bytes
        return {
            "ok": True,
            "before": before,
            "after": after,
            "before_workspace": before_ws,
            "after_workspace": workspace_after,
            "source_pool": source_pool,
            "source_releasable": source_releasable,
            "steps": ["reserve_targets", "reserve_workspace", "complete_group",
                      "return_source_to_own_pool"],
        }

    def diagnose_blocked(self, candidates: list[dict]) -> dict:
        self.last_diagnostic = {
            "reason": "all_blocked_no_inflight",
            "candidates": candidates,
            "pools": {name: pool.snapshot() for name, pool in self.pools.items()},
            "workspace_free": self.workspace_free,
        }
        return self.last_diagnostic

    def invariants(self) -> None:
        for pool in self.pools.values():
            pool.check_invariants()
        if self.workspace_used < 0 or self.workspace_used > self.workspace_total:
            raise AssertionError("workspace_used out of range")
