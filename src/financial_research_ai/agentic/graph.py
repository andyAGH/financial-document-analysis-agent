"""Compute an operating margin locally with a single LangGraph node."""

from decimal import Decimal
from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph


# State describes the data shared between steps. The margin comes later.
class FinancialState(TypedDict):
    revenue: Decimal
    operating_income: Decimal
    margin_pct: NotRequired[Decimal]


# A node reads the current state and returns just the fields it changes.
def calculate_margin(state: FinancialState) -> dict[str, Decimal]:
    revenue = state["revenue"]
    income = state["operating_income"]
    if not revenue.is_finite() or revenue <= 0 or not income.is_finite():
        raise ValueError("Use finite amounts and positive revenue.")
    return {"margin_pct": income / revenue * 100}


def build_graph():
    builder = StateGraph(FinancialState)
    builder.add_node("calculate_margin", calculate_margin)

    # Edges determine the execution order.
    builder.add_edge(START, "calculate_margin")
    builder.add_edge("calculate_margin", END)

    # Compile the definition into a runnable graph. No calculation runs yet.
    return builder.compile()
