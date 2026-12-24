"""State and search results shared by the controlled and autonomous graphs."""

from decimal import Decimal
from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph.message import add_messages

from ..search import Hit


class ResearchState(TypedDict):
    question: str
    messages: NotRequired[Annotated[list[AIMessage | ToolMessage], add_messages]]
    hits: NotRequired[list[Hit]]
    query: NotRequired[str]
    searches: NotRequired[list[str]]
    checks: NotRequired[list[AIMessage]]
    rewrites: NotRequired[list[AIMessage]]
    rerank_costs: NotRequired[list[Decimal | None]]
    repeated: NotRequired[bool]
    decision: NotRequired[str]
    evidence_ids: NotRequired[list[int]]
    assessment: NotRequired[AIMessage]
    response: NotRequired[AIMessage]
    answer: NotRequired[str]
    margin: NotRequired[dict[str, str]]
    calculation: NotRequired[str]


def normalize_query(query: str) -> str:
    """Ignore case and whitespace when checking for a repeated search."""
    return " ".join(query.split()).casefold()


def matched_tool_result(state: ResearchState):
    """Only accept a result for the single tool request that preceded it."""
    plan, result = state["messages"][-2:]
    if not isinstance(plan, AIMessage) or len(plan.tool_calls) != 1:
        raise ValueError("Expected a single tool request.")
    call = plan.tool_calls[0]
    if (not isinstance(result, ToolMessage) or result.status != "success"
            or result.name != call["name"] or result.tool_call_id != call["id"]):
        raise ValueError("Missing or mismatched tool result.")
    return call, result


def merge_results(state: ResearchState, query: str, result: dict) -> dict:
    # Append new passages without moving any previous citation IDs.
    unique = {h.chunk_id: h for h in state.get("hits", [])}
    for hit in result["hits"]:
        unique.setdefault(hit.chunk_id, hit)
    update = {"hits": list(unique.values()), "searches": [*state.get("searches", []), query]}
    if "ranking" in result:
        update["rerank_costs"] = [*state.get("rerank_costs", []), result["ranking"].rerank_cost]
    return update
