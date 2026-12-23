"""Command-line entry point."""

import argparse
import os
from getpass import getpass
from pathlib import Path
from importlib.metadata import version


def main() -> None:
    parser = argparse.ArgumentParser(prog="financial-research-ai")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('financial-research-ai')}"
    )
    commands = parser.add_subparsers(dest="command")
    sample = commands.add_parser("analyze", help="Send synthetic results to OpenAI")
    sample.add_argument("--model", default="gpt-6.1-terra", help="Default: %(default)s")
    sample.add_argument("--prompt-key", action="store_true", help="Read a key privately")
    read = commands.add_parser("read", help="Extract annual report text locally")
    read.add_argument("pdf", type=Path)
    read.add_argument("--page", type=int, help="Read one PDF page, starting at 1")
    read.add_argument("--output", type=Path, help="Write extracted pages to a new JSON file")
    chunk = commands.add_parser("chunk", help="Split PDFs into page-linked JSON passages")
    chunk.add_argument("pdfs", nargs="+", type=Path)
    chunk.add_argument("--size", type=int, default=200, help="Maximum words (default 200)")
    chunk.add_argument("--overlap", type=int, default=30, help="Repeated words (default 30)")
    chunk.add_argument("--output", required=True, type=Path, help="New JSON file")
    embed_cmd = commands.add_parser("embed", help="Embed chunk text with OpenAI and save locally")
    embed_cmd.add_argument("chunks", type=Path)
    embed_cmd.add_argument("--db", type=Path, help="SQLite path (defaults to input with .sqlite3)")
    embed_cmd.add_argument("--prompt-key", action="store_true", help="Read a key privately")
    find = commands.add_parser("search", help="Rank passages using the selected retrieval mode")
    ask_cmd = commands.add_parser("ask", help="Send retrieved passages to GPT for a cited answer")
    evaluate = commands.add_parser("evaluate", help="Run the Toyota RAG benchmark")
    evaluate.add_argument("--cases", type=Path, default=Path("eval/toyota.json"))
    evaluate.add_argument("--output", type=Path, help="New JSON results file")
    evaluate.add_argument("--retrieval-only", action="store_true", help="Skip answers and grading. Rerank still calls GPT")
    for command in (find, ask_cmd):
        command.add_argument("question")
    for command in (find, ask_cmd, evaluate):
        command.add_argument("--mode", choices=("vector", "bm25", "hybrid", "rerank"), default="vector")
        command.add_argument("--top-k", type=int, default=5, help="Maximum passages (default 5)")
        command.add_argument("--db", type=Path, default=Path("reports/toyota_chunks.sqlite3"))
        command.add_argument("--prompt-key", action="store_true", help="Read a key privately")
    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    if args.command == "chunk":
        from .chunking import export_chunks

        try:
            export_chunks(args.pdfs, args.output, args.size, args.overlap)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Chunk error: {error}\n")
        return

    if args.command == "read":
        from .reports import show_report

        try:
            show_report(args.pdf, args.page, args.output)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Report error: {error}\n")
        return

    import sqlite3
    if args.command == "evaluate" and args.mode == "bm25" and args.retrieval_only:
        from .evaluation import evaluate

        try:
            evaluate(None, args.db, args.cases, args.top_k, True, args.output, args.mode)
        except (ValueError, OSError, sqlite3.Error) as error:
            parser.exit(1, f"Data error: {error}\n")
        return

    if args.command == "search" and args.mode == "bm25":
        from .rerank import show_search

        try:
            show_search(None, args.db, args.question, args.top_k, args.mode)
        except (ValueError, OSError, sqlite3.Error) as error:
            parser.exit(1, f"Data error: {error}\n")
        return

    key = (getpass("OpenAI API key: ") if args.prompt_key else os.getenv("OPENAI_API_KEY", "")).strip()
    if not key:
        parser.error("Set OPENAI_API_KEY or use --prompt-key.")

    from openai import APIError, OpenAI

    from .analysis import SAMPLE, analyze_sample
    from .errors import describe_error
    from .pricing import estimate_usd

    try:
        with OpenAI(api_key=key, timeout=60, max_retries=0) as client:
            if args.command == "evaluate":
                from .evaluation import evaluate

                evaluate(client, args.db, args.cases, args.top_k, args.retrieval_only, args.output, args.mode)
                return
            if args.command == "ask":
                from .ask import ask

                ask(client, args.db, args.question, args.top_k, args.mode)
                return
            if args.command == "search":
                from .rerank import show_search

                show_search(client, args.db, args.question, args.top_k, args.mode)
                return
            if args.command == "embed":
                from .embeddings import embed

                embed(client, args.chunks, args.db or args.chunks.with_suffix(".sqlite3"))
                return
            print(SAMPLE, flush=True)
            response = analyze_sample(client, args.model)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"Data error: {error}\n")
    except APIError as error:
        parser.exit(1, describe_error(error, key) + "\n")

    model = response.model or args.model
    print(f"Model: {model}")
    if usage := response.usage:
        print(f"Tokens: {usage.input_tokens} input, {usage.output_tokens} output, "
              f"{usage.total_tokens} total")
        cost = estimate_usd(model, usage)
        if cost is None:
            print("Estimated cost: unavailable (unknown model pricing)")
        else:
            amount = f"{cost:.6f}" if cost == round(cost, 6) else f"{cost:.8f}"
            print(f"Estimated cost: ${amount} USD")
    else:
        print("Estimated cost: unavailable (no usage returned)")
    if response.status != "completed" or not response.output_text.strip():
        parser.exit(1, "No complete analysis returned.\n")
    print(response.output_text)


if __name__ == "__main__":
    main()
