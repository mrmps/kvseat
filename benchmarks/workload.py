"""NetworkX 3.4.2 function repairs and upstream pytest grading.

Only call grade in an isolated, disposable worker without network or secrets.
The AST checks constrain the task but do not sandbox model-generated code.
"""

import ast
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
names = [
    "is_edge_cover",
    "is_triad",
    "topological_sort",
    "is_dominating_set",
    "cut_size",
    "average_clustering",
    "is_chordal",
    "radius",
    "all_simple_paths",
    "minimum_cycle_basis",
    "is_distance_regular",
    "has_bridges",
    "lowest_common_ancestor",
    "node_boundary",
    "flow_hierarchy",
    "closeness_vitality",
    "wiener_index",
    "is_graphical",
    "tree_broadcast_time",
    "is_eulerian",
    "maximal_matching",
    "dominance_frontiers",
    "make_max_clique_graph",
    "rich_club_coefficient",
    "number_of_walks",
    "constraint",
    "voronoi_cells",
    "maximal_independent_set",
    "reciprocity",
    "k_core",
    "weisfeiler_lehman_graph_hash",
    "non_randomness",
]


def catalog():
    import networkx

    base = Path(networkx.__file__).parent
    tasks = []
    for f in sorted((base / "algorithms").rglob("*.py")):
        if "tests" in f.parts or f.name.startswith("_"):
            continue
        test = f.parent / "tests" / ("test_" + f.name)
        if not test.exists():
            continue
        s = f.read_text()
        lines = s.splitlines(True)
        tests = test.read_text()
        for n in ast.parse(s).body:
            if (
                not isinstance(n, ast.FunctionDef)
                or n.name.startswith("_")
                or not ast.get_docstring(n)
            ):
                continue
            a = n.body[0].end_lineno
            b = n.end_lineno
            if not (1 <= b - a <= 28) or f"nx.{n.name}(" not in tests:
                continue
            tasks.append(
                {
                    "file": str(f.relative_to(base)),
                    "test": str(test.relative_to(base)),
                    "name": n.name,
                    "a": a,
                    "b": b,
                    "signature": lines[n.lineno - 1].strip(),
                    "body": textwrap.dedent("".join(lines[a:b])).strip(),
                }
            )
    return tasks


def held(t):
    return t["file"].count("/") == 1


def cases(path, name):
    text = path.read_text()
    nodes = ast.parse(text).body
    tests = []
    for top in nodes:
        cls = isinstance(top, ast.ClassDef)
        for n in top.body if cls else [top]:
            if not isinstance(n, ast.FunctionDef) or not n.name.startswith("test"):
                continue
            code = ast.get_source_segment(text, n)
            if "nx." + name + "(" in code:
                tests.append(((top.name + "::" if cls else "") + n.name, code))
    assert len(tests) >= 2, name
    return sorted(tests, key=lambda x: ("raises(" in x[1], len(x[1])))


def tasks(count=32):
    import networkx

    assert networkx.__version__ == "3.4.2" and 0 < count <= len(names)
    base = Path(networkx.__file__).parent
    targets = {t["name"]: t for t in catalog() if held(t)}
    out = []
    for name in names[:count]:
        t = targets[name].copy()
        t.pop("body")
        lines = (base / t["file"]).read_text().splitlines(True)
        head = "".join(lines[: t["a"]])
        fn = "def " + head.rsplit("\ndef ", 1)[-1]
        n = ast.parse(fn).body[0]
        sig = "".join(fn.splitlines(True)[: n.body[0].lineno - 1]).rstrip()
        doc = "".join(fn.splitlines(True)[n.body[0].lineno - 1 :])
        assert sig.startswith("def " + name + "(") and sig.endswith(":")
        masked = head + "    raise NotImplementedError()\n" + "".join(lines[t["b"] :])
        tests = cases(base / t["test"], name)
        smoke, example = tests[0]
        context = masked
        # Follow graph APIs used by this module when the file alone is short.
        related = sorted((base / "algorithms").glob("*.py"))
        refs = set(re.findall(r"nx\.(\w+)\(", masked))
        candidates = [
            p for p in related if p.name != "__init__.py" and p != base / t["file"]
        ]

        def relevance(p, refs=refs):
            defs = set(re.findall(r"^def (\w+)\(", p.read_text(), re.MULTILINE))
            return len(defs & refs)

        for p in sorted(candidates, key=relevance, reverse=True):
            if len(context) >= 39000:
                break
            context += (
                "\n# Related source: networkx/"
                + str(p.relative_to(base))
                + "\n"
                + p.read_text()
            )
        if len(masked) > 39000:
            start = max(0, min(len(masked) - 39000, len(head) - 21000))
            context = masked[start : start + 39000]
        else:
            context = context[:39000]
        prompt = f"""You are repairing NetworkX 3.4.2. The implementation of {name} in networkx/{t["file"]} was removed. Restore its behavior without changing other functions or tests. Here is the repository snapshot, starting with the target module.

{context}

Task: restore {name}. Choose one inspection before writing code. Reply only READ TEST for a public upstream test or READ SOURCE for the nearby definitions. Do not write a patch yet."""
        t.update(
            signature=sig,
            doc=doc,
            prompt=prompt,
            smoke=smoke,
            example=example,
            source=masked[max(0, len(head) - 2500) : len(head) + 2500],
        )
        out.append(t)
    return out


def source(t, reply):
    read_test = bool(
        re.search(r"\btest[s]?\b", reply, re.IGNORECASE)
    ) and not re.search(r"READ SOURCE", reply, re.IGNORECASE)
    content = (
        t["test"] + "\n" + t["example"] if read_test else t["file"] + "\n" + t["source"]
    )
    return f"Read result from networkx/{content}\n\nWrite the complete Python implementation of {t['name']}. Your patch will be run against a public test. Return code only."


def feedback(result):
    return f"Public pytest result for {result['name']}:\n{result['log']}\n\nReview your implementation. Correct any errors and handle edge cases. Submit the complete final code even if the public test passed. Return only the function."


def body_for(t, reply, extended=False):
    text = reply.rstrip()
    if text.lstrip().startswith("```"):
        text = re.sub(r"^\s*```(?:python|py)?\s*\n", "", text)
    text = textwrap.dedent(text.split("```")[0].rstrip()).strip()
    tree = ast.parse(text)
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef):
        fn = tree.body[0]
        if fn.name != t["name"]:
            raise ValueError("Wrong target function")
        text = textwrap.dedent("\n".join(text.splitlines()[fn.body[0].lineno - 1 :]))
        tree = ast.parse(text)
    if not text or len(text) > 6000:
        raise ValueError("Empty or oversized function body")
    allowed = {"numpy", "warnings", "math", "itertools", "collections"}
    if extended:
        allowed.update(
            {
                "networkx",
                "networkx.algorithms",
                "networkx.exception",
                "networkx.utils",
                "copy",
                "random",
                "hashlib",
                "heapq",
                "functools",
                "statistics",
                "operator",
                "bisect",
            }
        )
    for n in ast.walk(tree):
        if (
            isinstance(
                n,
                (
                    ast.With,
                    ast.ClassDef,
                    ast.Global,
                    ast.Nonlocal,
                ),
            )
            or isinstance(n, ast.ImportFrom)
            and (
                not extended
                or n.level
                or n.module not in allowed
                or any(a.name.startswith("_") or a.name == "*" for a in n.names)
            )
            or isinstance(n, ast.Import)
            and any(a.name not in allowed for a in n.names)
            or isinstance(n, ast.Name)
            and n.id
            in {
                "eval",
                "exec",
                "open",
                "compile",
                "exit",
                "quit",
                "os",
                "sys",
                "subprocess",
                "__import__",
                "globals",
                "locals",
                "getattr",
                "setattr",
                "breakpoint",
            }
            or isinstance(n, ast.Attribute)
            and n.attr.startswith("__")
            and not (
                n.attr == "__class__"
                and isinstance(n.value, ast.Name)
                and n.value.id == "G"
            )
        ):
            raise ValueError("Unsupported import or operation")
    return text


def grade(t, reply, final=False, extended=False):
    import networkx

    r = {"name": t["name"], "ok": False, "body": "", "log": ""}
    try:
        body = body_for(t, reply, extended)
        r["body"] = body
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "networkx"
            shutil.copytree(
                Path(networkx.__file__).parent,
                pkg,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            path = pkg / t["file"]
            lines = path.read_text().splitlines(True)
            patch = (
                "".join(lines[: t["a"]])
                + textwrap.indent(body, "    ")
                + "\n"
                + "".join(lines[t["b"] :])
            )
            ast.parse(patch)
            path.write_text(patch)
            target = "networkx/" + t["test"]
            smoke = target + "::" + t["smoke"]
            args = [target, "--deselect", smoke] if final else [smoke]
            p = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-q",
                    "--tb=short",
                    "--disable-warnings",
                    "-x",
                    *args,
                ],
                cwd=tmp,
                env={
                    "PATH": os.environ["PATH"],
                    "OPENBLAS_NUM_THREADS": "1",
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "PYTHONHASHSEED": "1",
                },
                capture_output=True,
                text=True,
                timeout=25,
                check=False,
            )
            log = p.stdout + p.stderr
            r["ok"] = p.returncode == 0 and bool(re.search(r"\b[1-9]\d* passed", log))
            r["log"] = log[-1400:]
    except (SyntaxError, ValueError, subprocess.TimeoutExpired) as e:
        r["log"] = str(e)[:500]
    return r


def extend(rows):
    import networkx

    assert networkx.__version__ == "3.4.2"
    base = Path(networkx.__file__).parent
    files = {
        str(p.relative_to(base)): p.read_text()
        for p in sorted((base / "algorithms").rglob("*.py"))
        if "tests" not in p.parts and not p.name.startswith("_")
    }

    def words(text):
        return set(re.findall(r"[a-z]{4,}", text.lower()))

    vocab = {path: words(text) for path, text in files.items()}
    counts = Counter(w for ws in vocab.values() for w in ws)
    defs = {
        k: set(re.findall(r"^def (\w+)\(", v, re.MULTILINE)) for k, v in files.items()
    }
    for t in rows:
        path = t["file"]
        lines = files[path].splitlines(True)
        masked = (
            "".join(lines[: t["a"]])
            + "    raise NotImplementedError()\n"
            + "".join(lines[t["b"] :])
        )
        terms = words(masked)
        focus = words(t["doc"] + t["name"])
        refs = set(re.findall(r"nx\.(\w+)\(", masked))

        def rank(other, terms=terms, focus=focus, refs=refs):
            overlap = sum(
                (1 + int(w in focus)) * math.log(len(files) / counts[w])
                for w in sorted(terms & vocab[other])
            )
            return 5 * len(refs & defs[other]) + overlap / max(
                1, math.sqrt(len(vocab[other]))
            )

        text = masked
        paths = [path]
        for sibling in sorted(files, key=rank, reverse=True):
            if sibling == path:
                continue
            if len(text) > 105000:
                break
            text += "\n# Related source: networkx/" + sibling + "\n" + files[sibling]
            paths.append(sibling)
        assert len(paths) == len(set(paths))
        yield t, text


def fit(items, model=None):
    from transformers import AutoTokenizer

    tok = (
        AutoTokenizer.from_pretrained(model, local_files_only=True)
        if model is not None
        else AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    )

    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    out = []
    sizes = {}
    for item, text in items:
        t = item.copy()
        pre = t["prompt"].split("\n\n", 1)[0]
        suffix = t["prompt"].rsplit("\n\nTask:", 1)[1]
        context = tok.decode(ids(text)[:19500])
        assert "raise NotImplementedError()" in context and t["signature"] in context
        t["prompt"] = f"# networkx/{t['file']}\n{pre}\n\n{context}\n\nTask:{suffix}"
        start = [{"role": "user", "content": t["prompt"]}]
        n = len(
            tok.apply_chat_template(start, tokenize=True, add_generation_prompt=True)
        )
        body = "```python\n" + t["signature"] + "\n" + t["doc"]
        extra = feedback({"name": t["name"], "log": ""})
        lengths = []
        for read in ("READ SOURCE", "READ TEST"):
            chat = start + [
                {"role": "assistant", "content": ""},
                {"role": "user", "content": source(t, read)},
                {"role": "assistant", "content": body + "```"},
                {"role": "user", "content": extra},
            ]
            prompt = (
                tok.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True
                )
                + body
            )
            lengths.append(len(ids(prompt)))
        # Estimate prompt growth for two 320-token patches and one test log.
        limit = max(lengths) + 12 + 640 + 1400 + 128
        assert 17000 <= n <= 21000 and limit < 32768, (t["name"], n, limit)
        sizes[t["name"]] = [n, limit]
        out.append(t)
    return out, sizes
