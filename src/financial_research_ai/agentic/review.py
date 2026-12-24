"""Human decisions for one live CLI run. Only the CLI can grant an extension."""

import json
from uuid import uuid4

from langchain_core.tools import tool
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field

from .guardrails import screen


class Clarification(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(strict=True, min_length=1, max_length=300)


@tool(args_schema=Clarification)
def ask_human(question: str) -> str:
    """Ask one short clarification about the company, period, metric, scope or amounts. Never ask for approval or secrets."""
    reply = interrupt({"kind": "clarify", "question": question})
    if not isinstance(reply, str) or len(reply) > 500:
        raise ValueError("Invalid clarification.")
    screen(reply, limit=500)
    return reply.strip()


def approve_extension(state):
    """Resume the exact pending call without repeating the paid planning node."""
    call = state["messages"][-1].tool_calls[0]
    approved = interrupt({"kind": "budget", "limits": state["needs_approval"],
                          "tool": call["name"], "args": call["args"]})
    if approved is not True:
        return stopped(state, "Budget extension declined.")
    return {"extended": state["needs_approval"], "needs_approval": []}


def stopped(state, reason):
    return {"stopped": reason, "answer": reason + " Answer withheld.",
            "hits": state.get("hits", []), "searches": state.get("searches", [])}


def prompt_user(request):
    # Quote model-generated strings so they cannot inject terminal control sequences.
    try:
        if request["kind"] == "budget":
            print("Budget approval required for one extra action. Additional API charges may apply.")
            print("Increase by one: " + ", ".join(request["limits"]))
            print(request["tool"], json.dumps(request["args"], ensure_ascii=True))
            return input("Type APPROVE to proceed, or Enter to decline: ").strip().upper() == "APPROVE"
        if request["kind"] == "clarify":
            print("Agent clarification:", json.dumps(request["question"], ensure_ascii=True))
            print("Reply with financial details only. Your reply goes to GPT. Never enter credentials.")
            while True:
                reply = input("Your reply (Enter to cancel): ").strip()
                if len(reply) <= 500:
                    return reply
                print("Use at most 500 characters.")
    except (EOFError, KeyboardInterrupt):
        return False if request["kind"] == "budget" else ""
    raise ValueError("Unknown review request.")


def review_stream(graph, initial):
    # A new checkpoint thread per question prevents approvals leaking across turns.
    config = {"configurable": {"thread_id": uuid4().hex}, "recursion_limit": 40}
    command = initial
    while True:
        pending = None
        for kind, data in graph.stream(command, config, stream_mode=["updates", "values"]):
            if kind == "updates" and "__interrupt__" in data:
                pending, = data["__interrupt__"]
            else:
                yield kind, data
        if pending is None:
            return
        command = Command(resume=prompt_user(pending.value))
