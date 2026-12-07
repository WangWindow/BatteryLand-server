"""Injectable clocks for room deadlines."""

from __future__ import annotations

import asyncio
import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Injectable time source for join and round deadlines."""

    def now(self) -> float:
        """Return the current time in seconds on an arbitrary monotonic scale."""
        ...

    async def sleep_until(self, deadline: float) -> None:
        """Sleep until ``deadline`` has passed."""
        ...


class SystemClock:
    """The production clock: monotonic time and real sleeps."""

    def now(self) -> float:
        """Return the monotonic clock."""
        return time.monotonic()

    async def sleep_until(self, deadline: float) -> None:
        """Sleep until the monotonic deadline."""
        delay = deadline - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
