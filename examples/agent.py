"""Review files with a local vLLM server. Each selected file is sent to the server."""

import argparse
import asyncio
import os
from pathlib import Path

from openai import AsyncOpenAI

from kvseat import SessionPool

READ_SOURCE = {
    "type": "function",
    "function": {
        "name": "read_source",
        "description": "Read the file assigned to this review.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}


async def review(client: AsyncOpenAI, pool: SessionPool, model: str, path: Path) -> str:
    prompt = f"Read {path.name}. Summarize its purpose and flag one possible bug."
    messages = [{"role": "user", "content": prompt}]

    # Estimate one token per file byte, plus space for the tool schema and both replies.
    async with pool.session(
        prompt_tokens=512 + len(prompt.encode()),
        growth_tokens=path.stat().st_size + 96 + 256,
    ):
        first = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[READ_SOURCE],
            tool_choice={"type": "function", "function": {"name": "read_source"}},
            temperature=0,
            max_tokens=96,
        )
        assistant = first.choices[0].message
        calls = assistant.tool_calls or []
        if len(calls) != 1 or calls[0].function.name != "read_source":
            raise RuntimeError(
                "Expected a named read_source tool call. Check vLLM tool support."
            )

        # Only read the CLI-selected path. The model cannot choose a different file.
        source = await asyncio.to_thread(path.read_text, encoding="utf-8")
        messages.extend(
            [
                assistant.model_dump(exclude_none=True),
                {"role": "tool", "tool_call_id": calls[0].id, "content": source},
            ]
        )
        final = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[READ_SOURCE],
            tool_choice="none",
            temperature=0,
            max_tokens=256,
        )
        text = final.choices[0].message.content
        if not text:
            raise RuntimeError(
                "Empty review. Check the model's reasoning token budget."
            )
        return text


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--capacity-tokens", type=int, required=True, help="GPU KV cache size in tokens"
    )
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    pool = SessionPool(args.capacity_tokens, reserve_tokens=args.capacity_tokens // 10)
    async with AsyncOpenAI(
        base_url=args.base_url, api_key=os.environ.get("VLLM_API_KEY", "local")
    ) as client:
        results = await asyncio.gather(
            *(review(client, pool, args.model, path) for path in args.files),
            return_exceptions=True,
        )
    for path, result in zip(args.files, results, strict=True):
        print(f"\n{path}\n{result}")
    print(f"\n{pool.stats}")
    if any(isinstance(result, BaseException) for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
