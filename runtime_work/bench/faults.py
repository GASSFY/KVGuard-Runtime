"""T20 one-shot test-only failpoints for reserve/write/publish/retire/output/shutdown stages."""
from __future__ import annotations

FAILPOINTS = (
    "after_reserve",
    "during_write",
    "before_publish",
    "after_old_retire",
    "output_send_interrupt",
    "before_worker_shutdown",
)


class InjectedFault(RuntimeError):
    def __init__(self, name: str):
        super().__init__(f"injected fault: {name}")
        self.name = name


class FailpointInjector:
    def __init__(self):
        self._armed: dict[str, object] = {}
        self.hits: list[dict] = []

    def arm(self, name: str, action=None) -> None:
        if name not in FAILPOINTS:
            raise ValueError(f"unknown failpoint {name!r}; allowed {FAILPOINTS}")
        self._armed[name] = action

    def is_armed(self, name: str) -> bool:
        return name in self._armed

    def hit(self, name: str, *args, **kwargs):
        if name not in FAILPOINTS:
            raise ValueError(f"unknown failpoint {name!r}")
        if name not in self._armed:
            return None
        action = self._armed.pop(name)  # one-shot
        self.hits.append({"name": name, "args": [str(a) for a in args][:4]})
        if callable(action):
            return action(*args, **kwargs)
        raise InjectedFault(name)

    def hit_count(self, name: str) -> int:
        return sum(1 for row in self.hits if row["name"] == name)
