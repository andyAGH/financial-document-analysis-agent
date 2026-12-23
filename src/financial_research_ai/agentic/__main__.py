"""Run a local margin calculation or a cited research workflow."""

import argparse
import os
import sys
from pathlib import Path
from decimal import Decimal, InvalidOperation

from langsmith import tracing_context

from .graph import FinancialState, build_graph


def amount(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Enter a number such as 120 or 21.5.") from None


def main():
    parser = argparse.ArgumentParser(description="Financial LangGraph workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    diagram = commands.add_parser("graph", help="Print or save the research workflow offline")
    diagram.add_argument("--output", type=Path, help="New .md or .mmd file")
    margin = commands.add_parser("margin", help="Calculate operating margin locally")
    margin.add_argument("--revenue", type=amount, required=True)
    margin.add_argument("--operating-income", type=amount, required=True)
    margin.add_argument("--trace", action="store_true", help="Show state snapshots")
    research = commands.add_parser("ask", help="Answer a question using indexed reports")
    research.add_argument("question")
    research.add_argument("--mode", choices=("vector", "bm25", "hybrid", "rerank"), default="vector")
    research.add_argument("--top-k", type=int, default=5)
    research.add_argument("--max-retries", type=int, choices=range(4), default=1,
                          help="Extra searches after insufficient evidence (default 1)")
    research.add_argument("--directory", type=Path, help="Chroma index directory")
    research.add_argument("--path-output", type=Path, help="Save this run as a new .md or .mmd diagram")
    research.add_argument("--trace", action="store_true", help="Show node updates locally")

    # Keep the original calculator syntax from lesson 1 working.
    argv = sys.argv[1:]
    if argv and argv[0].startswith("--") and argv[0] != "--help":
        argv.insert(0, "margin")
    args = parser.parse_args(argv)
    if args.command == "graph":
        from .visualize import show_graph

        try:
            show_graph(args.output)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        return
    if args.command == "ask":
        if not os.getenv("OPENAI_API_KEY", "").strip():
            parser.error("Set OPENAI_API_KEY before asking.")
        from .research import ask

        try:
            ask(args.question, args.top_k, args.mode, args.directory, args.trace, args.max_retries,
                args.path_output)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        return

    initial: FinancialState = {"revenue": args.revenue, "operating_income": args.operating_income}
    graph = build_graph()
    try:
        with tracing_context(enabled=False):
            if args.trace:
                # stream runs the graph once and yields its state at each step.
                for state in graph.stream(initial, stream_mode="values"):
                    step = "After calculate_margin" if "margin_pct" in state else "Input"
                    print(step, {key: str(value) for key, value in state.items()})
                result = state
            else:
                result = graph.invoke(initial)
    except ValueError as error:
        parser.error(str(error))
    print(f"Operating margin: {result['margin_pct']:.2f}%")


if __name__ == "__main__":
    main()
