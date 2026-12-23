"""LangChain report commands and offline checks."""

import argparse
import sysconfig
from importlib.metadata import version
from pathlib import Path


def check() -> None:
    from langchain_core.documents import Document
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langsmith import tracing_context

    from .chain import build_chain, split_pages, temporary_store

    print(f"Python platform: {sysconfig.get_platform()}")
    for name in ("langchain", "langchain-openai", "langchain-chroma", "chromadb"):
        print(name, version(name))
    print("Adapters:", ChatOpenAI.__name__, OpenAIEmbeddings.__name__)
    question = "Synthetic operating income"
    pages = [Document(page_content=text, metadata={"source": "fixture.pdf", "page": i})
             for i, text in enumerate([question, "Synthetic headcount"], 1)]

    def verify_prompt(prompt):
        content = prompt.to_messages()[-1].content
        if '"page": 1' not in content or "fixture.pdf" not in content or "headcount" in content:
            raise ValueError("Expected only the matching page in the prompt.")
        return "offline fixture"

    with tracing_context(enabled=False):
        store = temporary_store(DeterministicFakeEmbedding(size=32))
        try:
            store.add_documents(split_pages(pages))
            retriever = store.as_retriever(search_kwargs={"k": 1})
            result = build_chain(retriever, RunnableLambda(verify_prompt)).invoke(question)
            if result != "offline fixture":
                raise ValueError("Unexpected chain result.")
        finally:
            store.delete_collection()
    print("PASS: splitter, temporary Chroma, retrieval, prompt and simulated response.")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain report pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Run an offline smoke test with synthetic vectors")
    preview = commands.add_parser("preview", help="Check PDF ingestion locally")
    preview.add_argument("pdfs", nargs="+", type=Path)
    comparison = commands.add_parser("compare", help="Compare both splitters on layout text")
    comparison.add_argument("pdfs", nargs="+", type=Path)
    comparison.add_argument("--page", type=int, help="Show chunk boundaries on this PDF page")
    comparison.add_argument("--budgets", action="store_true",
                            help="Compare original, character, word and token budgets")
    embed = commands.add_parser("embed", help="Send word chunks to OpenAI and persist in Chroma")
    embed.add_argument("pdfs", nargs="+", type=Path)
    embed.add_argument("--directory", type=Path, help="Chroma directory (default .chroma/toyota_words)")
    search = commands.add_parser("search", help="Search existing Chroma passages")
    search.add_argument("question")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--directory", type=Path)
    search.add_argument("--verify-exact", action="store_true", help="Compare with a local full scan")
    ask = commands.add_parser("ask", help="Generate a cited answer from Chroma passages")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--directory", type=Path)
    ev = commands.add_parser("evaluate", help="Benchmark SDK and LangChain retrieval")
    ev.add_argument("--db", type=Path, default=Path("reports/toyota_chunks.sqlite3"))
    ev.add_argument("--cases", type=Path, default=Path("eval/toyota.json"))
    ev.add_argument("--directory", type=Path)
    ev.add_argument("--top-k", type=int, default=5)
    ev.add_argument("--retrieval-only", action="store_true")
    ev.add_argument("--output", type=Path)
    for command in (search, ask, ev):
        command.add_argument("--mode", choices=("vector", "bm25", "hybrid", "rerank"), default="vector")
    args = parser.parse_args()
    if getattr(args, "mode", None) == "rerank":
        if not 1 <= args.top_k <= 20:
            parser.error("Reranking requires --top-k between 1 and 20.")
        if getattr(args, "verify_exact", False):
            parser.error("--verify-exact requires vector search.")
    try:
        if args.command == "check":
            check()
        elif args.command == "evaluate":
            from .benchmark import evaluate
            evaluate(args)
        elif args.command == "ask":
            import os

            if not os.getenv("OPENAI_API_KEY", "").strip():
                parser.error("Set OPENAI_API_KEY before asking.")
            from .ask import show_ask
            from .vectorstore import DIRECTORY

            show_ask(args.directory or DIRECTORY, args.question, args.top_k, args.mode)
        elif args.command == "search":
            import os

            if args.mode != "bm25" and not os.getenv("OPENAI_API_KEY", "").strip():
                parser.error("Set OPENAI_API_KEY before searching.")
            from .retriever import show_search
            from .vectorstore import DIRECTORY

            if args.mode == "rerank":
                from .ask import show_ask
                show_ask(args.directory or DIRECTORY, args.question, args.top_k, args.mode, search_only=True)
            else:
                show_search(args.directory or DIRECTORY, args.question, args.top_k, args.verify_exact, args.mode)
        elif args.command == "embed":
            import os

            if not os.getenv("OPENAI_API_KEY", "").strip():
                parser.error("Set OPENAI_API_KEY before embedding.")
            from .vectorstore import DIRECTORY, embed_reports

            embed_reports(args.pdfs, args.directory or DIRECTORY)
        elif args.command == "compare":
            from .compare import compare, compare_budgets

            if args.budgets:
                compare_budgets(args.pdfs, args.page)
            else:
                for path in args.pdfs:
                    compare(path, args.page)
        else:
            from .loader import load_pages
            from .splitter import split_pages

            for path in args.pdfs:
                pages = load_pages(path)
                chunks = split_pages(pages)
                print(f"{path.name}: {len(pages)} pages, {len(chunks)} chunks")
    except ImportError as exc:
        parser.exit(1, f"Use .venv-langchain with the langchain extra. {exc}\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Setup error: {exc}\n")


if __name__ == "__main__":
    main()
