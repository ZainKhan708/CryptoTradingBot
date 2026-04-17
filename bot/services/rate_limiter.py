from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class PoolState:
    quota: int
    window_s: float = 30.0
    used: int = 0
    reset_at: float = 0.0


class WeightedPoolRateLimiter:
    def __init__(self, defaults: Optional[dict[str, int]] = None):
        defaults = defaults or {"public": 4000, "private": 4000, "spot": 4000}
        now = time.time()
        self._pools = {k: PoolState(v, reset_at=now + 30.0) for k, v in defaults.items()}
        self._lock = asyncio.Lock()

    async def acquire(self, pool: str, weight: int = 1) -> None:
        async with self._lock:
            state = self._pools.setdefault(pool, PoolState(4000, reset_at=time.time() + 30.0))
            now = time.time()
            if now >= state.reset_at:
                state.used = 0
                state.reset_at = now + state.window_s
            if state.used + weight <= state.quota:
                state.used += weight
                return
            sleep_for = max(0.0, state.reset_at - now)
        await asyncio.sleep(sleep_for)
        await self.acquire(pool, weight)

    def update_from_headers(self, pool: str, headers: dict[str, str]) -> None:
        state = self._pools.get(pool)
        if not state:
            return
        reset_ms = headers.get("gw-ratelimit-reset")
        remaining = headers.get("gw-ratelimit-remaining")
        limit = headers.get("gw-ratelimit-limit")
        if limit and limit.isdigit():
            state.quota = int(limit)
        if remaining and remaining.isdigit():
            state.used = max(0, state.quota - int(remaining))
        if reset_ms and reset_ms.isdigit():
            state.reset_at = time.time() + (int(reset_ms) / 1000.0)
