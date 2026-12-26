"""Strip generated source and logs, then summarize measured end-to-end runs."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import median


def export(local, output):
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(local.glob("*-*-*.json")):
        run = json.loads(path.read_text())
        for agent in run["rows"]:
            for t in agent["turns"]:
                t.pop("reply")
                if "log" in t:
                    t["timeout"] = "timed out after" in t.pop("log")
        (output / path.name).write_text(json.dumps(run, separators=(",", ":")) + "\n")


def summarize(folder, rate):
    inputs = {}
    results = []
    baselines = {}
    for path in sorted(folder.glob("*-*-*.json")):
        run = json.loads(path.read_text())
        agents = run["rows"]
        n = len(agents)
        if n != 32 or len({a["name"] for a in agents}) != n:
            raise ValueError(f"incomplete run {path}")
        key = run["scenario"], run["trial"]
        prompts = [(a["name"], a["turns"][0]["sha"]) for a in agents]
        if inputs.setdefault(key, prompts) != prompts:
            raise ValueError(f"unmatched prompts in {path}")
        turns = [t for a in agents for t in a["turns"]]
        if [t["j"] for t in turns] != [0, 1, 2] * n or any(
            a["ok"] != a["turns"][-1]["ok"] for a in agents
        ):
            raise ValueError(f"inconsistent grading {path}")
        resumed = [t for t in turns if t["j"]]
        passed = [a["name"] for a in agents if a["ok"]]
        if run["mode"] == "stock":
            baselines[key] = set(passed)
        seconds = run["seconds"]
        if any(
            not (
                0 <= t["start"] < t["end"] <= seconds
                and 0 < t["first"] <= t["s"]
                and 0 <= t["hit"] <= t["n"]
            )
            for t in turns
        ):
            raise ValueError(f"inconsistent measurements {path}")
        results.append(
            {
                "run": path.stem,
                "scenario": key[0],
                "trial": key[1],
                "seconds": seconds,
                "passed": len(passed),
                "attempts_per_min": 60 * n / seconds,
                "passes_per_min": 60 * len(passed) / seconds,
                "median_resume_s": median(t["first"] for t in resumed),
                "p95_first_reply_s": sorted(
                    a["turns"][0]["start"] + a["turns"][0]["first"] for a in agents
                )[ceil(0.95 * n) - 1],
                "p95_finish_s": sorted(a["end"] for a in agents)[ceil(0.95 * n) - 1],
                "resume_hit_pct": 100
                * sum(t["hit"] for t in resumed)
                / sum(t["n"] for t in resumed),
                "output_tokens_per_s": sum(t["out"] for t in turns) / seconds,
                "device_gib": max(t["device"] for t in turns) / 2**30,
                "timeouts": sum(t["timeout"] for t in resumed),
                "gpu_usd_per_1k_attempts": rate * seconds * 1000 / n,
                "gpu_usd_per_pass": rate * seconds / len(passed) if passed else None,
                "passed_tasks": " ".join(passed),
            }
        )
    if not results:
        raise SystemExit("No trials found. Run a benchmark and use --export.")
    for row in results:
        baseline = baselines.get((row["scenario"], row["trial"]))
        passed = set(row["passed_tasks"].split())
        row["lost_vs_stock"] = (
            " ".join(sorted(baseline - passed)) if baseline is not None else "unpaired"
        )
        row["gained_vs_stock"] = (
            " ".join(sorted(passed - baseline)) if baseline is not None else "unpaired"
        )
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        for row in results:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )
            print(
                f"{row['run']:20} {row['seconds']:6.1f}s  {row['passed']:2}/32  {row['attempts_per_min']:5.1f} jobs/min  {row['median_resume_s']:5.2f}s resume"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export local runs into the output directory first",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--gpu-usd-per-second", type=float, default=0.001192)
    args = parser.parse_args()
    if args.export:
        export(Path("local"), args.output)
    summarize(args.output, args.gpu_usd_per_second)
