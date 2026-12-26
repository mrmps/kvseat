"""Share a token budget across entire agent sessions on one asyncio loop."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

__all__ = ["SessionPool", "Stats"]


@dataclass(frozen=True)
class Stats:
    capacity_tokens: int
    used_tokens: int
    active: int
    waiting: int
    peak_active: int
    peak_tokens: int


def _check(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class SessionPool:
    """Reserve estimated KV tokens in FIFO order across requests and tool waits.

    Share one pool per replica. Capacity is measured in tokens before reserve.
    A session must fit by itself. Use asyncio.wait_for on the agent for deadlines.
    """

    def __init__(
        self,
        capacity_tokens: int,
        *,
        reserve_tokens: int = 0,
        block_size: int = 16,
        max_sessions: int | None = None,
    ):
        _check("capacity_tokens", capacity_tokens, 1)
        _check("reserve_tokens", reserve_tokens)
        _check("block_size", block_size, 1)
        if max_sessions is not None:
            _check("max_sessions", max_sessions, 1)
        self._capacity = (capacity_tokens - reserve_tokens) // block_size * block_size
        if self._capacity < block_size:
            raise ValueError("leave at least one block after reserve_tokens")
        self._block = block_size
        self._limit = max_sessions
        self._used = self._active = self._peak = self._peak_tokens = 0
        self._queue: deque[tuple[int, asyncio.Future[None]]] = deque()
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def stats(self) -> Stats:
        """A snapshot of reservations, not actual device memory."""
        return Stats(
            self._capacity,
            self._used,
            self._active,
            len(self._queue),
            self._peak,
            self._peak_tokens,
        )

    def _wake(self) -> None:
        while self._queue:
            cost, ready = self._queue[0]
            if ready.cancelled():
                self._queue.popleft()
                continue
            if self._used + cost > self._capacity or self._active == self._limit:
                break
            self._queue.popleft()
            self._used += cost
            self._active += 1
            self._peak = max(self._peak, self._active)
            self._peak_tokens = max(self._peak_tokens, self._used)
            ready.set_result(None)

    @asynccontextmanager
    async def session(
        self, prompt_tokens: int, *, growth_tokens: int = 0
    ) -> AsyncIterator[None]:
        """Hold room for the full conversation including replies and tool output."""
        _check("prompt_tokens", prompt_tokens, 1)
        _check("growth_tokens", growth_tokens)
        cost = (
            (prompt_tokens + growth_tokens + self._block - 1)
            // self._block
            * self._block
        )
        if cost > self._capacity:
            raise ValueError(
                f"session needs {cost} tokens including growth and block rounding, "
                f"but only {self._capacity} are usable"
            )
        loop = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not loop:
            raise RuntimeError("create one SessionPool per event loop")
        self._loop = loop
        ticket = (cost, loop.create_future())
        ready = ticket[1]
        self._queue.append(ticket)
        self._wake()
        try:
            await ready
            yield
        finally:
            # Cancellation can arrive after admission but before the waiter resumes.
            if ready.cancelled():
                if ticket in self._queue:
                    self._queue.remove(ticket)
            else:
                self._used -= cost
                self._active -= 1
            self._wake()
