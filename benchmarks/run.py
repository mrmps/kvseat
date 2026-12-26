"""Reproduce from the repository root with modal run -m benchmarks.run."""

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import modal

from benchmarks import workload as tools
from kvseat import SessionPool

root = Path("local")
app = modal.App("kvseat-benchmark")
volume = modal.Volume.from_name(
    os.environ.get("KVSEAT_VOLUME", "kvseat-models"), create_if_missing=True
)
rev = tools.REVISION
model = f"/cache/hub/models--{tools.MODEL.replace('/', '--')}/snapshots/{rev}"
runner = modal.Image.debian_slim(python_version="3.11").pip_install(
    "networkx==3.4.2", "pytest==8.3.5", "numpy==2.2.6", "scipy==1.15.3"
)
serving = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.23.0")
    .env(
        {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "HF_HUB_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
        }
    )
    .uv_pip_install(
        "transformers==5.8.1", "peft==0.19.1", "flash-linear-attention==0.5.0"
    )
)
prepare_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("networkx==3.4.2", "transformers==4.57.3", "jinja2>=3.1")
    .env({"HF_HOME": "/cache"})
)


@app.function(
    image=prepare_image.add_local_python_source("benchmarks", "kvseat"),
    volumes={"/cache": volume},
    timeout=1200,
)
def prepare():
    from huggingface_hub import snapshot_download

    snapshot_download(
        tools.MODEL, revision=rev, allow_patterns=["*.safetensors", "*.json", "*.txt"]
    )
    volume.commit()
    short = tools.tasks()
    long, _ = tools.fit(list(tools.extend(tools.tasks())), model)
    return short, long


@app.function(
    image=runner.add_local_python_source("benchmarks", "kvseat"),
    block_network=True,
    restrict_modal_access=True,
    single_use_containers=True,
    max_containers=16,
    cpu=1,
    timeout=95,
)
def grade(t, reply, final):
    return tools.grade(t, reply, final)


@app.function(
    image=serving.add_local_python_source("benchmarks", "kvseat"),
    volumes={"/cache": volume},
    gpu="H100",
    memory=64000,
    cpu=8,
    timeout=1000,
    single_use_containers=True,
)
async def play(tasks, mode, gib):
    cap = 320
    seqs = 8
    os.environ.update(
        VLLM_USE_V2_MODEL_RUNNER="1",
        PYTORCH_CUDA_ALLOC_CONF="pinned_use_cuda_host_register:True,pinned_num_register_threads:8",
        CUDA_HOME="/usr/local/lib/python3.12/site-packages/nvidia/cu13",
        VLLM_USE_FLASHINFER_SAMPLER="0",
    )
    import pynvml
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    now = time.perf_counter
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=model,
            dtype="bfloat16",
            max_model_len=32768,
            enable_prefix_caching=True,
            block_size=16,
            max_num_seqs=seqs,
            max_num_batched_tokens=8192,
            kv_cache_memory_bytes=gib * 2**30,
            disable_log_stats=False,
            seed=42,
        )
    )
    begin = now()

    async def infer(slot, j, prompt, budget):
        ids = tok.encode(prompt, add_special_tokens=False)
        params = SamplingParams(
            temperature=0,
            max_tokens=budget,
            stop=["```"] if j > 0 else None,
            output_kind=RequestOutputKind.DELTA,
        )
        start = now()
        first = None
        text = []
        nt = 0
        async for r in engine.generate(
            {"prompt_token_ids": ids, "cache_salt": slot},
            params,
            request_id=f"{slot}-{j}",
        ):
            o = r.outputs[0]
            if o.token_ids and first is None:
                first = now() - start
            text.append(o.text)
            nt += len(o.token_ids)
        end = now()
        return {
            "j": j,
            "start": start - begin,
            "end": end - begin,
            "s": end - start,
            "first": first,
            "n": len(ids),
            "out": nt,
            "reply": "".join(text),
            "hit": r.num_cached_tokens,
            "stop": o.finish_reason,
            "device": pynvml.nvmlDeviceGetMemoryInfo(h).used,
            "sha": hashlib.sha256(prompt.encode()).hexdigest(),
        }

    await infer("warm", -1, "Example word. " * 3650, 8)
    limit = int(mode[5:]) if mode.startswith("fixed") else len(tasks)
    sem = asyncio.Semaphore(limit)
    pool = SessionPool(capacity_tokens=gib * 2**30 // 147456, reserve_tokens=32768)

    async def agent(t):
        name = t["name"]
        admission = sem
        if mode == "kvseat":
            initial = tok.apply_chat_template(
                [{"role": "user", "content": t["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            admission = pool.session(
                len(tok.encode(initial, add_special_tokens=False)),
                growth_tokens=4608 + 2 * cap,
            )
        async with admission:
            started = now()
            chat = [{"role": "user", "content": t["prompt"]}]
            turns = []
            pre = "```python\n" + t["signature"] + "\n" + t["doc"]
            for j in range(3):
                p = tok.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True
                )
                if j:
                    p += pre
                row = await infer(name, j, p, cap if j else 12)
                turns.append(row)
                reply = row["reply"]
                if j == 0:
                    response = tools.source(t, reply)
                else:
                    start = now()
                    check = await grade.remote.aio(t, reply, j == 2)
                    row["tool_s"] = now() - start
                    row["ok"] = check["ok"]
                    row["log"] = check["log"]
                    if j == 2:
                        break
                    response = tools.feedback(check)
                chat.extend(
                    [
                        {
                            "role": "assistant",
                            "content": pre + reply + "```" if j else reply,
                        },
                        {"role": "user", "content": response},
                    ]
                )
            print(
                "DONE",
                mode,
                name,
                [x["hit"] for x in turns],
                [x["out"] for x in turns],
                check["ok"],
                round(now() - begin, 2),
                flush=True,
            )
            return {
                "name": name,
                "turns": turns,
                "ok": check["ok"],
                "end": now() - begin,
                "elapsed": now() - started,
            }

    begin = now()
    try:
        rows = await asyncio.gather(*(agent(t) for t in tasks))
        elapsed = now() - begin
        return {
            "mode": mode,
            "revision": rev,
            "kv_gib": gib,
            "seqs": seqs,
            "cap": cap,
            "peak_sessions": pool.stats.peak_active if mode == "kvseat" else None,
            "seconds": elapsed,
            "rows": rows,
        }
    finally:
        engine.shutdown()


@app.local_entrypoint()
def run(
    scenario: str = "long", mode: str = "kvseat", trial: int = 1, stage: bool = False
):
    root.mkdir(parents=True, exist_ok=True)
    if stage:
        short, long = prepare.remote()
        for key, items in [("short", short), ("long", long)]:
            (root / f"{key}.json").write_text(json.dumps(items))
        return
    if scenario not in ("short", "long", "mixed") or mode not in (
        "stock",
        "fixed12",
        "fixed16",
        "fixed20",
        "kvseat",
    ):
        raise ValueError("See README for scenarios and policies")
    dataset = "short.json" if scenario == "short" else "long.json"
    tasks = json.loads((root / dataset).read_text())
    gib = 62
    if scenario == "mixed":
        short = json.loads((root / "short.json").read_text())
        assert [t["name"] for t in short] == [t["name"] for t in tasks]
        tasks[::2] = short[::2]
        gib = 48
    if trial % 2 == 0:
        tasks.reverse()
    out = play.remote(tasks, mode, gib)
    out.update(scenario=scenario, trial=trial)
    path = root / f"{scenario}-{mode}-{trial}.json"
    path.write_text(json.dumps(out))
    print(path, out["seconds"], sum(x["ok"] for x in out["rows"]))
