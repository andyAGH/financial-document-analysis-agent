"""Local, read-only financial tools served over MCP standard input and output."""

import argparse
import asyncio
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from langsmith import tracing_context
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from .guardrails import screen
from .mcp_policy import BLOCKED, bounded, definitions
from .tools import RatioInput, SearchInput, UnsafePassage, calculate_ratio, local_search_tool


def rejected(reason):
    return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text=reason)])


def build_server(directory=None, top_k=5, mode="bm25"):
    if mode not in ("bm25", "hybrid"):
        raise ValueError("Choose bm25 or hybrid.")
    if not 1 <= top_k <= 20:
        raise ValueError("Use --top-k between 1 and 20.")
    server = Server("financial-document-analysis")

    @lru_cache(maxsize=1)
    def search_tool():
        # Discovery and arithmetic work even when no Chroma index exists.
        return local_search_tool(directory, top_k, mode)

    @server.list_tools()
    async def list_tools():
        return definitions(mode)

    def execute(name, arguments):
        with tracing_context(enabled=False):
            if name == "calculate_ratio":
                args = RatioInput.model_validate(arguments)
                return {"formula": calculate_ratio.invoke(args.model_dump())}
            if name == "search_reports":
                args = SearchInput.model_validate(arguments)
                screen(args.query, limit=500)
                # A LangChain tool call retains the artifact with stable chunk IDs.
                result = search_tool().invoke({"type": "tool_call", "id": "search",
                                               "name": name, "args": args.model_dump()})
                return bounded({"hits": [asdict(hit) for hit in result.artifact["hits"]]})
            return rejected("Unknown financial tool.")

    # Validate with the published Pydantic models so errors never echo raw arguments.
    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        try:
            return await asyncio.to_thread(execute, name, arguments)
        except UnsafePassage:
            return rejected(BLOCKED)
        except ValidationError:
            return rejected("Invalid arguments. Check the required fields and types in tools/list.")
        except ValueError:
            if name == "calculate_ratio":
                return rejected("The denominator must be nonzero.")
            return rejected("Search rejected. Check the query, report content and local Chroma index.")
        except Exception:
            return rejected("Tool execution failed. Check the local server configuration.")

    return server


async def serve(server):
    # stdout belongs to JSON-RPC. The client controls the lifetime of the pipes.
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bm25", "hybrid"), default="bm25",
                        help="Hybrid embeds queries using OpenAI. Default: local BM25.")
    parser.add_argument("--directory", type=Path, help="Existing Chroma index directory")
    parser.add_argument("--top-k", type=int, default=5, help="Search result limit (1-20)")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        parser.error("Use --top-k between 1 and 20.")
    asyncio.run(serve(build_server(args.directory, args.top_k, args.mode)))


if __name__ == "__main__":
    main()
