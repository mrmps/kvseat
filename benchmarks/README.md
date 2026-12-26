# Reproduce the coding-agent benchmark

From the repository root, inspect the checked-in trials with Python 3.10+.

```sh
python benchmarks/report.py
```

Each JSON contains one batch with per-task grades, prompt hashes, token counts, queue-inclusive completion times, model timings, cache hits and sampled GPU memory. The report regenerates [summary.csv](results/summary.csv). It checks the number of tasks, turn order, final grade consistency and initial prompt hashes across the available modes for each scenario and trial. Recomputing metrics requires no GPU. Generated patches, prompts and tool logs stay local to the person running inference.

## Run new trials

These commands consume paid Modal compute. Use Python 3.12 with an authenticated Modal workspace. Staging creates a model volume and two local datasets. Each inference invocation runs one H100 and isolated CPU graders.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install modal==1.7.1
modal run -m benchmarks.run --stage
for scenario in long mixed; do
  for trial in 1 2; do
    for mode in stock fixed12 fixed16 fixed20 kvseat; do
      modal run -m benchmarks.run --scenario "$scenario" --trial "$trial" --mode "$mode"
    done
  done
done
for trial in 1 2; do
  for mode in stock kvseat; do
    modal run -m benchmarks.run --scenario short --trial "$trial" --mode "$mode"
  done
done
python benchmarks/report.py --export --output local/report
```

Raw outputs go in `local/`, keyed by scenario, mode and trial. Repeating a key replaces that file. Use a clean directory for a separate experiment. The published trials ran in parallel on separate workers. Host and grader contention, floating-point differences across batches and test timeouts can affect both times and generated patches.

## What varies

Each run submits all 32 agents at time zero. Each agent has its own prefix-cache salt. Trial 2 reverses task order. This is a repeated workload of 32 distinct repairs in one library. Repeats are not independent problems.

| Scenario | Prompt tokens per agent | GPU KV cache |
|---|---:|---:|
| short | ~10,000 | 62 GiB |
| long | ~19,600 | 62 GiB |
| mixed | Alternating ~10,000 and ~19,600 | 48 GiB |

- **stock** admits every agent immediately.
- **fixed** wraps the entire agent in an asyncio semaphore with the indicated limit.
- **kvseat** charges the rendered first prompt plus 5,248 tokens of anticipated growth and reserves 32,768 tokens per replica. Its prompt counting time is included. All reservations last through final grading.

The model is [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. A BF16 KV token uses 36 layers × 2 arrays × 8 KV heads × 128 values × 2 bytes = 147,456 bytes. All modes run vLLM 0.23.0 AsyncLLM with the V2 runner, automatic prefix caching, 16-token blocks, up to eight concurrent sequences, 8,192 batched tokens and a 32,768-token context. Session concurrency and simultaneous sequences are separate limits.

## What counts as a pass

We remove one implementation in each of 32 NetworkX 3.4.2 modules. The agent chooses to inspect source or one public test, writes a draft and revises it using the real test result or validation error. Both patches receive the original function signature and docstring. The inspection has a 12-token budget and both patches have 320 tokens each. Sampling is greedy. A final patch must pass the module's other tests with the public test deselected. Import restrictions and a 25-second pytest timeout apply. Generated code is untrusted. Only execute it in disposable, restricted workers with network access disabled.

We also checked the grading pipeline separately on all 32 tasks. Original implementations passed both stages on every task. Replacing the body with an exception failed both stages on every task.

## How to read the numbers

Elapsed time starts after model loading, compilation and a warm-up call. It includes admission, inference, CPU tools, retries within the three turns and final grading. It excludes HTTP transport to the model because inference runs in-process. First reply includes admission delay. Resume measures median submission-to-first-token across 64 returning requests, after admission. Hit rate is cached tokens divided by total tokens on those requests. Device memory is the highest NVML sample taken at a request boundary. Throughput divides all completed attempts or generated tokens by elapsed time. Cost estimates use a configurable H100 rate of $0.001192 per second and exclude CPU, memory, storage and startup. Use `--gpu-usd-per-second` for a different rate.

The 12-session long trial in reverse order took 118.9 seconds, compared with 47.6 seconds in the first run. The longest individual grading call on that outlier was 5.9 seconds. The underlying cause is unknown. Both runs are included. The first 16-session long trial also includes a grader timeout. Small differences between policies in this sweep should be treated as inconclusive.
