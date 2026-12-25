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
    tool_cmd = commands.add_parser("tool", help="Inspect, plan or run a report search")
    action = tool_cmd.add_mutually_exclusive_group(required=True)
    action.add_argument("--schema", action="store_true", help="Print the OpenAI tool definition")
    action.add_argument("--plan", metavar="QUESTION", help="Ask GPT to propose a tool call without executing it")
    action.add_argument("--execute", metavar="QUESTION", help="Run one GPT-requested search and get a cited answer")
    tool_cmd.add_argument("--trace", action="store_true", help="Show tool call and result IDs for --execute")
    action.add_argument("--query", help="Search indexed reports with local BM25")
    tool_cmd.add_argument("--top-k", type=int, help="Local search limit (default 5)")
    tool_cmd.add_argument("--directory", type=Path, help="Chroma index directory")
    diagram = commands.add_parser("graph", help="Print or save the research workflow offline")
    diagram_mode = diagram.add_mutually_exclusive_group()
    diagram_mode.add_argument("--autonomous", action="store_true", help="Let GPT choose each next action")
    diagram_mode.add_argument("--use-tools", action="store_true", help="Show the ToolNode workflow")
    diagram.add_argument("--human-review", action="store_true", help="Show human review in the autonomous graph")
    diagram.add_argument("--output", type=Path, help="New .md or .mmd file")
    margin = commands.add_parser("margin", help="Calculate operating margin locally")
    margin.add_argument("--revenue", type=amount, required=True)
    margin.add_argument("--operating-income", type=amount, required=True)
    margin.add_argument("--trace", action="store_true", help="Show state snapshots")
    research = commands.add_parser("ask", help="Answer a question using indexed reports")
    history_cmd = commands.add_parser("history", help="Read completed exchanges from SQLite offline")
    history_cmd.add_argument("--thread-id", required=True)
    research.add_argument("question")
    research.add_argument("--thread-id", help="Persist an autonomous conversation under this ID")
    research_mode = research.add_mutually_exclusive_group()
    research_mode.add_argument("--autonomous", action="store_true", help="Let GPT choose each next action")
    research_mode.add_argument("--use-tools", action="store_true", help="Let GPT choose report search or ratio calculation")
    research.add_argument("--mode", choices=("vector", "bm25", "hybrid", "rerank"), help="Default: vector locally, bm25 with --mcp")
    research.add_argument("--mcp", action="store_true", help="Use the local MCP server with --autonomous (bm25 or hybrid)")
    research.add_argument("--human-review", action="store_true", help="Allow clarification and require approval for one extra action")
    research.add_argument("--full-context", action="store_true", help="Resend full search history with --autonomous")
    research.add_argument("--top-k", type=int, default=5)
    research.add_argument("--max-retries", type=int, choices=range(4), default=1,
                          help="Extra searches after insufficient evidence (default 1)")
    research.add_argument("--directory", type=Path, help="Chroma index directory")
    research.add_argument("--path-output", type=Path, help="Save this run as a new .md or .mmd diagram")
    research.add_argument("--langsmith", action="store_true", help="Export a content-free step trace to LangSmith")
    research.add_argument("--trace", action="store_true", help="Show node updates locally")

    # Accept the original calculator flags without the margin subcommand.
    argv = sys.argv[1:]
    if argv and argv[0].startswith("--") and argv[0] != "--help":
        argv.insert(0, "margin")
    args = parser.parse_args(argv)
    if getattr(args, "human_review", False) and not args.autonomous:
        parser.error("--human-review requires --autonomous.")
    if args.command == "tool":
        from .tools import run_tool, show_execution, show_plan

        if args.trace and args.execute is None:
            parser.error("--trace requires --execute.")
        if args.query is None and args.execute is None and (args.directory is not None or args.top_k is not None):
            parser.error("--directory and --top-k apply only to --query or --execute.")
        if (args.plan is not None or args.execute is not None) and not os.getenv("OPENAI_API_KEY", "").strip():
            parser.error("Set OPENAI_API_KEY before using --plan or --execute.")

        k = 5 if args.top_k is None else args.top_k
        try:
            if args.execute is not None:
                show_execution(args.execute, args.directory, k, args.trace)
            elif args.plan is not None:
                show_plan(args.plan)
            else:
                run_tool(args.query, args.directory, k)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        return
    if args.command == "graph":
        from .visualize import show_graph

        try:
            show_graph(args.output, args.use_tools, args.autonomous, args.human_review)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        return
    if args.command == "history":
        from .memory import history
        try:
            turns = history(args.thread_id)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        if not turns:
            print("No completed turns for this thread.")
        for number, turn in enumerate(turns, 1):
            print(f"{number}. {turn['question']}\n{turn['answer']}\n")
        return
    if args.command == "ask":
        if args.mcp and not args.autonomous:
            parser.error("--mcp requires --autonomous.")
        args.mode = args.mode or ("bm25" if args.mcp else "vector")
        if args.mcp and args.mode not in ("bm25", "hybrid"):
            parser.error("--mcp supports --mode bm25 or hybrid.")
        if args.thread_id is not None and not args.autonomous:
            parser.error("--thread-id requires --autonomous.")
        if args.full_context and not args.autonomous:
            parser.error("--full-context requires --autonomous.")
        if not os.getenv("OPENAI_API_KEY", "").strip():
            parser.error("Set OPENAI_API_KEY before asking.")
        from .research import ask

        try:
            ask(args.question, args.top_k, args.mode, args.directory, args.trace, args.max_retries,
                args.path_output, args.use_tools, args.autonomous, args.full_context, args.thread_id,
                args.human_review, langsmith=args.langsmith, mcp=args.mcp)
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
