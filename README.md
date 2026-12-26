# KVSeat

A tiny asyncio queue for multi-turn agents sharing one vLLM replica. Reserve an estimated number of KV cache tokens while each agent reads, calls tools, and resumes. Smaller conversations can run together. Larger ones use more of the budget.

Python 3.10+ · zero runtime dependencies · no vLLM patch

```sh
pip install "kvseat @ git+https://github.com/mrmps/kvseat.git@v0.1.0"
```

## Try it without a GPU

```python
import asyncio
from kvseat import SessionPool

pool = SessionPool(capacity_tokens=48_000, reserve_tokens=4_000)

async def agent(name, prompt_tokens):
    async with pool.session(prompt_tokens, growth_tokens=4_000):
        print(name, pool.stats.active, "active")
        await asyncio.sleep(0.05)  # Replace with your entire agent run.

async def main():
    await asyncio.gather(agent("A", 18_000), agent("B", 18_000), agent("C", 8_000))
    print(pool.stats)

asyncio.run(main())
```

A and B each reserve 22,000 tokens. C needs another 12,000 and waits for a slot. The final snapshot should show two peak sessions and zero tokens in use. See [the cancellation and recovery example](examples/batch.py) for a batch with a failed tool call.

## Use it with vLLM

Create a single pool at application startup. Put the context manager **around the conversation**, including time spent waiting for tools. Keep the same replica and append to the same prompt prefix across turns.

```python
async with pool.session(prompt_tokens=19_600, growth_tokens=5_248):
    draft = await agent.write_patch()
    feedback = await run_tests(draft)
    final = await agent.repair(draft, feedback)
```

[Run the working OpenAI client example](examples/agent.py) from a clone with a local vLLM server that supports named tool calls. It sends only the files you select. Replace the model ID and capacity with your server’s values.

```sh
uv run --no-project --with . --with openai python examples/agent.py \
  --model Qwen/Qwen3-4B-Instruct-2507 --capacity-tokens 450000 \
  kvseat/__init__.py examples/agent.py
```

For Qwen3 we tested vLLM 0.23.0 with `--enable-auto-tool-choice --tool-call-parser hermes`. Look for `GPU KV cache size` in the server logs. The example conservatively budgets one token per source byte and leaves 10% headroom.

Defaults to `http://localhost:8000/v1`. Use `--base-url` and `VLLM_API_KEY` to configure the client.

## Pick a budget

| Setting | What to use |
|---|---|
| `capacity_tokens` | Total GPU KV cache capacity reported by one replica, in tokens. This differs from the model's per-request context length. |
| `reserve_tokens` | Headroom for estimation error or other users. Defaults to 0. |
| `block_size` | Cache block size in tokens. Defaults to 16. |
| `max_sessions` | Optional hard cap on simultaneous agents. Defaults to no additional cap. |
| `prompt_tokens` | Token count of the initial rendered chat including templates. |
| `growth_tokens` | Expected cumulative extra tokens including tool returns and generated text. Defaults to 0. |

KVSeat rounds each reservation up to a block. It rejects a session that cannot fit on its own with `ValueError`. Waiters enter in arrival order, so a large request can hold up smaller ones. Wrap the entire agent in `asyncio.wait_for` to bound queue time plus execution. Exceptions and cancellations release reservations.

`pool.stats` exposes usable capacity after headroom and block rounding, reserved tokens, active and waiting counts, and peak active sessions and tokens. These are local estimates. KVSeat cannot pin GPU pages, measure actual cache occupancy or stop an agent from outgrowing its estimate.

Use one pool per event loop and dedicated replica. Multiple processes with separate pools can oversubscribe the same GPU. Enable prefix caching. Avoid nesting sessions in the same pool. If every prompt fits, your service prioritizes first response, or tool waits dominate, admission can hurt.

## Measurements

**On the long-prompt workload, KVSeat completed 32 repairs in 43.6 seconds on average. Stock vLLM took 71.5 seconds.** That works out to 64% more attempts per minute and 39% lower estimated GPU cost per attempt. A fixed cap of 20 got close at 44.6 seconds and beat KVSeat on mixed lengths.

One H100 per run, Qwen3-4B-Instruct-2507, vLLM 0.23.0, 32 NetworkX repairs. Each agent inspects a file or test, writes a patch, receives real test feedback and revises the patch. We ran each configuration twice, reversing submission order on the second run.

| Prompts | Policy | Time | Jobs/min | Resume | First p95 | Reused | Passes / 32 | GPU $/1k |
|---|---|---:|---:|---:|---:|---:|---|---:|
| long | stock | 71.5 s | 26.8 | 16.10 s | 14.0 s | 0.0% | 8, 9 | $2.67 |
| long | fixed12 | 83.2 s | 23.1 | 1.89 s | 67.0 s | 95.3% | 9, 10 | $3.10 |
| long | fixed16 | 52.4 s | 36.7 | 1.31 s | 28.5 s | 95.3% | 11, 10 | $1.95 |
| long | fixed20 | 44.6 s | 43.0 | 1.90 s | 29.7 s | 94.3% | 9, 9 | $1.66 |
| long | kvseat | 43.6 s | 44.1 | 1.32 s | 30.5 s | 95.3% | 9, 9 | $1.62 |
| mixed | stock | 55.8 s | 34.4 | 11.87 s | 9.9 s | 0.0% | 9, 10 | $2.08 |
| mixed | fixed12 | 43.2 s | 44.5 | 0.08 s | 31.8 s | 94.0% | 9, 8 | $1.61 |
| mixed | fixed16 | 39.7 s | 48.3 | 0.30 s | 26.8 s | 94.0% | 10, 8 | $1.48 |
| mixed | fixed20 | 37.5 s | 51.2 | 1.27 s | 24.3 s | 91.6% | 9, 9 | $1.40 |
| mixed | kvseat | 40.0 s | 48.0 | 0.20 s | 27.3 s | 94.0% | 8, 8 | $1.49 |
| short | stock | 28.8 s | 66.8 | 3.56 s | 5.8 s | 91.7% | 7, 8 | $1.07 |
| short | kvseat | 29.9 s | 64.3 | 1.01 s | 19.4 s | 91.7% | 8, 9 | $1.11 |

Times are warm batch means. Jobs/min uses total attempts over total time. Resume averages the two median return times to first token. First p95 includes time waiting outside vLLM. Reused is the fraction of returning prompt tokens served from cache. Passes are shown separately per trial. GPU estimates use $0.001192/s and exclude CPU, memory and startup.

**Tradeoffs.** The long workload's p95 first reply increased from 14.0 to 30.5 seconds. One long trial lost a previously solved task and gained another. On mixed lengths the queue passed fewer tasks in both trials. Batching can change greedy generations, and the tests include occasional timeouts. Short prompts already had a 92% cache hit rate and finished faster on stock. Compare against a tuned fixed limit on your workload before deploying.

See [the reproduction guide](benchmarks/README.md) and [per-run measurements](benchmarks/results/summary.csv).

[MIT license](LICENSE)
