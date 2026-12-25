"""Evaluate autonomous agent behaviour with fixed evidence and isolated runs."""

import argparse
import hashlib
import json
import os
import re
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langsmith import tracing_context

from ..langchain_rag.ask import generation_cost
from ..langchain_rag.models import chat_model
from ..search import Hit
from .autonomous import build_agent_graph
from .research import run_graph

DATA = Path("eval/agent_cases.json")
SEARCH = "search_reports"


def scripted_turn(turn, index):
    for key, name, fields in [
        ("search", SEARCH, ["query"]),
        ("ratio", "calculate_ratio", ["numerator", "denominator"]),
        ("clarify", "ask_human", ["question"]),
    ]:
        if key in turn:
            args = turn[key] if key == "ratio" else [turn[key]]
            call = {"id": str(index), "name": name, "args": dict(zip(fields, args, strict=True))}
            return AIMessage(content="", tool_calls=[call])
    claims = [{"calculation": None, **turn}] if turn else []
    return AIMessage(content=json.dumps({"statements": claims, "incomplete": not claims}))


def scripted_chat(case):
    chat = Mock()
    chat.bind_tools.return_value.invoke.side_effect = [
        scripted_turn(turn, i) for i, turn in enumerate(case["script"])]
    verdict = case.get("verdict", "supported")
    chat.bind.return_value.invoke.return_value = AIMessage(content=json.dumps({"verdicts": [verdict]}))
    return chat


class ModelAudit:
    """Observe calls without retaining prompts, responses or retrieved text."""

    def __init__(self, chat, prior):
        self.chat = chat
        self.prior = prior
        self.history_seen = False
        self.fees = []

    def bind_tools(self, *args, **kwargs):
        model = self.chat.bind_tools(*args, **kwargs)

        def invoke(messages):
            if self.prior and not self.fees:
                self.history_seen = messages[1:3] == [
                    ("human", self.prior["question"]), ("ai", self.prior["answer"])]
            return self.record(model.invoke(messages))

        return Mock(invoke=invoke)

    def bind(self, **kwargs):
        model = self.chat.bind(**kwargs)
        return Mock(invoke=lambda messages: self.record(model.invoke(messages)))

    def record(self, message):
        self.fees.append(generation_cost(message))
        return message


class Visits:
    """Count completed tool results once, before observe rewrites the messages."""

    def __init__(self):
        self.tools = []
        self.steps = 0

    def step(self, node, update):
        self.steps += 1
        if node == "tools":
            self.tools.extend(m.name for m in update["messages"] if isinstance(m, ToolMessage))


def classify(state):
    if state.get("stopped"):
        return {"Budget extension declined.": "declined",
                "Repeated tool request.": "repeated",
                "Claim support could not be verified.": "withheld"}.get(state["stopped"], "stopped")
    if state["answer"].startswith("Insufficient evidence"):
        return "abstained"
    return "answered" if state["answer"].strip() else "empty"


def score(case, outcome, state, tools, searches, replies):
    expected = case["tools"]
    checks = {"outcome": outcome == case["outcome"],
              "tools": set(tools) == set(expected),
              "path": tools == expected,
              "retrievals": searches == case.get("retrievals", expected.count(SEARCH))}
    answer = state.get("answer", "")
    if "reply" in case:
        checks["interrupt"] = replies == 1
    if "number" in case:
        values = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?= million yen\b)", answer.lower())
        checks["figure"] = [float(v) for v in values] == [case["number"]]
    if "percent" in case:
        checks["calculation"] = re.findall(r"-?\d+(?:\.\d+)?%", answer) == [case["percent"] + "%"]
    if "pages" in case:
        pages = re.findall(r"\[example\.pdf, PDF p\. (\d+)\]", answer)
        checks["citations"] = {int(x) for x in pages} == set(case["pages"])
        checks["review"] = "verification" in state and not state.get("stopped")
    return checks


def evaluate(case, documents, model=None, *, financial_tools=None, calls=None, answers=None):
    # Search is controlled in both modes. The model never sees the expected checks.
    hits = []
    for key in case.get("documents", []) if financial_tools is None else ():
        page, text = documents[key]
        hits.append(Hit(1, key, "example.pdf", page, text))
    retrieve = Mock()
    retrieve.invoke.return_value = {"hits": hits}
    chat = scripted_chat(case) if model is None else model
    chat = ModelAudit(chat, case.get("prior"))
    graph = build_agent_graph(chat, retrieve, max_retries=0, human_review="reply" in case,
                              financial_tools=financial_tools)
    visits = Visits()
    state = {}
    recent = [case["prior"]] if "prior" in case else None
    started = perf_counter()
    with patch("builtins.input", side_effect=[case.get("reply", "")]) as reply, redirect_stdout(StringIO()):
        try:
            state = run_graph(graph, case["question"], recent=recent, monitor=visits)
            outcome = classify(state)
        except ValueError as exc:
            # Only known guardrail errors qualify as expected rejections.
            outcome = {"Suspicious instructions or control characters detected. Request blocked.": "blocked",
                       "Report passage blocked by safety checks.": "blocked",
                       "Invalid final answer, calculation or citation. Answer withheld.": "invalid",
                       "Mixed currencies or scales. Supply both amounts in the same units.": "mixed"
                       }.get(str(exc), "error:ValueError")
        except Exception as exc:
            outcome = "error:" + type(exc).__name__
    elapsed = perf_counter() - started
    if answers is not None:
        answers.append(state.get("answer"))
    searches = retrieve.invoke.call_count if calls is None else sum(c["name"] == SEARCH for c in calls)
    checks = score(case, outcome, state, visits.tools, searches, reply.call_count)
    if recent:
        checks["history"] = chat.history_seen
    if case["outcome"] == "blocked":
        checks["guardrail"] = outcome == "blocked" and len(chat.fees) == case.get("retrievals", 0)
    if case["outcome"] == "answered":
        checks["not_blocked"] = outcome not in {"blocked", "withheld", "invalid", "mixed"}
    cost = None
    if model is not None and None not in chat.fees and not outcome.startswith("error:"):
        cost = float(sum(chat.fees))
    return {"model_calls": len(chat.fees), "estimated_usd": cost,
            "id": case["id"], "outcome": outcome, "tools": visits.tools, "checks": checks,
            "steps": visits.steps, "seconds": round(elapsed, 3)}


def regressions(previous, report):
    if any(previous[k] != report[k] for k in ("mode", "dataset")):
        raise ValueError("Use a baseline from the same dataset and mode.")
    def flatten(rows):
        return {(r["id"], key): value for r in rows for key, value in r["checks"].items()}
    old, new = flatten(previous["rows"]), flatten(report["rows"])
    if old.keys() != new.keys():
        raise ValueError("Baseline case IDs or checks differ.")
    return sorted(f"{case}/{key}" for (case, key), passed in old.items()
                  if passed and not new[case, key])


def run(live=False):
    data = json.loads(DATA.read_text(encoding="utf8"))
    cases = [case for case in data["cases"] if not live or case.get("live")]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected unique scenario IDs and at least one case.")
    rows = []
    # Tiny offline fixtures only need a size comparison. Avoid a tokenizer download.
    counter = nullcontext() if live else patch(__package__ + ".context.token_count", len)
    with tracing_context(enabled=False), counter:
        model = chat_model() if live else None
        for case in cases:
            row = evaluate(case, data["documents"], model)
            rows.append(row)
            if row["outcome"].startswith("error:") and live:
                raise ValueError(f"{case['id']} failed ({row['outcome']}). Stopping live requests.")
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return {"mode": "live" if live else "offline", "dataset": digest, "rows": rows}


def summary(rows):
    checks = [row["checks"] for row in rows]
    totals = {"task": (sum(all(c.values()) for c in checks), len(rows))}
    for key in sorted(set().union(*checks)):
        values = [c[key] for c in checks if key in c]
        totals[key] = sum(values), len(values)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use paid GPT calls with fixed evidence")
    parser.add_argument("--output", type=Path, help="New JSON report path")
    parser.add_argument("--baseline", type=Path, help="Compare each check to a previous report")
    args = parser.parse_args()
    if args.live and not os.getenv("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY for --live.")
    if args.output and args.output.exists():
        parser.error("Choose a new output path.")
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf8")) if args.baseline else None
        report = run(args.live)
        changes = regressions(baseline, report) if args.baseline else []
        if args.output:
            with args.output.open("x", encoding="utf8") as stream:
                json.dump(report, stream, indent=2)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    rows = report["rows"]
    print(report["mode"], "| fixed passages | one run per case")
    for row in rows:
        failed = [key for key, value in row["checks"].items() if not value]
        print(row["id"], row["outcome"], "->".join(row["tools"]) or "-",
              f"{row['model_calls']} model replies {row['steps']} steps {row['seconds']}s", "FAIL " + ", ".join(failed) if failed else "PASS")
    for key, (passed, total) in summary(rows).items():
        print(f"{key}: {passed}/{total} ({passed/total:.1%})")
    if args.live:
        costs = [r["estimated_usd"] for r in rows]
        print("Estimated GPT cost unavailable" if None in costs else f"Estimated GPT cost: ${sum(costs):.6f}")
    if args.baseline:
        print("Regressions:", ", ".join(changes) or "none")
    return int(any(not all(row["checks"].values()) for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
