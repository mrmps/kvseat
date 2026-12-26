"""Run a local agent batch with cancellation, a failed tool, and queued work."""

import asyncio
import json
from dataclasses import asdict

from kvseat import SessionPool


async def main():
    pool = SessionPool(32_000, reserve_tokens=2_000)
    started = asyncio.Event()
    finish = asyncio.Event()
    events = []

    async def agent(name, tokens):
        async with pool.session(tokens, growth_tokens=2_000):
            events.append([name, "started", pool.stats.used_tokens])
            if name == "slow":
                started.set()
                await finish.wait()
            await asyncio.sleep(0)
            if name == "broken":
                raise RuntimeError("tool failure")
            events.append([name, "finished", pool.stats.used_tokens])
            return name

    slow = asyncio.create_task(agent("slow", 18_000))
    await started.wait()
    queued = asyncio.create_task(agent("abandoned", 14_000))
    broken = asyncio.create_task(agent("broken", 8_000))
    last = asyncio.create_task(agent("last", 27_000))
    await asyncio.sleep(0)
    queued.cancel()
    await asyncio.gather(queued, return_exceptions=True)
    finish.set()
    results = await asyncio.gather(slow, broken, last, return_exceptions=True)
    assert queued.cancelled() and not any(name == "abandoned" for name, _, _ in events)
    assert (
        results[0] == "slow"
        and isinstance(results[1], RuntimeError)
        and results[2] == "last"
    )
    assert pool.stats.used_tokens == pool.stats.active == pool.stats.waiting == 0
    assert pool.stats.peak_tokens <= pool.stats.capacity_tokens
    print(json.dumps({"events": events, "stats": asdict(pool.stats)}, indent=2))


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=5))
