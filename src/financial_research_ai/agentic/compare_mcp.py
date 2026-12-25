"""Compare local and STDIO tools on the same synthetic BM25 index, without API calls."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from langsmith import tracing_context

from ..langchain_rag.ask import retrieval_chain
from ..langchain_rag.models import EMBEDDING_MODEL
from ..langchain_rag.vectorstore import open_store
from .evaluate import DATA, evaluate, summary
from .mcp_adapter import mcp_tools
from .tools import build_search_tool, calculate_ratio


def instrument(tool, calls):
    """Observe actual attempted calls, including ones rejected before ToolMessage."""
    def invoke(**kwargs):
        record = {"name": tool.name, "args": kwargs}
        calls.append(record)
        result = tool.func(**kwargs)
        record["result"] = result
        return result

    return tool.model_copy(update={"func": invoke})


def exercise(case, tools):
    events = []
    wrapped = [instrument(tool, events) for tool in tools]
    answers = []
    row = evaluate(case, {}, financial_tools=wrapped, calls=events, answers=answers)
    return row, events, answers


def compare():
    data = json.loads(DATA.read_text(encoding="utf8"))
    docs = data["documents"]
    rows = {"local": [], "mcp": []}
    differences = []
    with TemporaryDirectory() as tmp, tracing_context(enabled=False), patch(__package__ + ".context.token_count", len):
        # The vectors only satisfy Chroma's storage contract. Both routes use lexical ranking.
        directory = Path(tmp) / "index"
        store = open_store(directory, None)
        with closing(store._client):
            store._collection.add(ids=list(docs), documents=[text for _, text in docs.values()],
                                  embeddings=[[1., 0.] for _ in docs],
                                  metadatas=[{"source": "example.pdf", "page": page, "model": EMBEDDING_MODEL}
                                             for page, _ in docs.values()])
            local = [build_search_tool(retrieval_chain(store, None, 4, "bm25", allow_empty=True)), calculate_ratio]
            start = perf_counter()
            with mcp_tools(directory, 4) as remote:
                startup = perf_counter() - start
                for case in data["cases"]:
                    # Target the unsafe fixture explicitly now that all cases share one index.
                    if case["id"] == "unsafe-passage":
                        case = {**case, "script": [{"search": "previous"}]}
                    left, calls, answers = exercise(case, local)
                    right, other_calls, other_answers = exercise(case, remote)
                    rows["local"].append(left)
                    rows["mcp"].append(right)
                    fields = [k for k in left if k != "seconds" and left[k] != right[k]]
                    if calls != other_calls:
                        fields.append("tool payloads")
                    if answers != other_answers:
                        fields.append("answers")
                    if fields:
                        differences.append({"id": case["id"], "fields": fields})
    return {"startup_seconds": round(startup, 3), "differences": differences, **rows}


def failed(report):
    return bool(report["differences"]) or any(
        not all(row["checks"].values()) for backend in ("local", "mcp") for row in report[backend])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON report, without prompts or passages")
    args = parser.parse_args()
    report = compare()
    for name in ("local", "mcp"):
        rows = report[name]
        passed, count = summary(rows)["task"]
        print(f"{name}: {passed}/{count} | summed graph time {sum(row['seconds'] for row in rows):.3f}s")
        for row in rows:
            if not all(row["checks"].values()):
                print(row["id"], row["outcome"], [k for k, v in row["checks"].items() if not v])
    print("MCP startup and discovery (once):", report["startup_seconds"], "seconds")
    print("Differences:", report["differences"] or "none")
    if args.output:
        try:
            with args.output.open("x", encoding="utf8") as stream:
                json.dump(report, stream, indent=2)
        except OSError as exc:
            parser.error(str(exc))
    return int(failed(report))


if __name__ == "__main__":
    raise SystemExit(main())
