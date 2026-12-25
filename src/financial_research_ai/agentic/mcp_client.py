"""Discover and call the local financial MCP server without an LLM."""

import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .guardrails import check_hits, screen
from .mcp_policy import BLOCKED, bounded, definitions

ALLOWED = {"search_reports", "calculate_ratio"}
TIMEOUT = 60


class ToolError(Exception):
    """A safe diagnostic for the local CLI."""


class Passage(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    score: float
    chunk_id: str = Field(min_length=1, max_length=1024)
    source: str = Field(min_length=1, max_length=512)
    page: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=50000)


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hits: list[Passage] = Field(max_length=20)


class RatioResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    formula: str = Field(min_length=1, max_length=500)


class FinancialClient:
    def __init__(self, session, tools, mode="bm25", top_k=5):
        self.session = session
        self.top_k = top_k
        # Never forward server-provided descriptions or schemas to the model.
        expected = {tool.name: tool for tool in definitions(mode)}
        if len(tools) != len(expected) or {t.name for t in tools} != ALLOWED:
            raise ToolError("Unexpected, duplicate or missing MCP tools.")
        for tool in tools:
            trusted = expected[tool.name]
            if tool.inputSchema != trusted.inputSchema:
                raise ToolError("MCP input schema changed. Check the server version.")
        self.tools = expected

    async def call(self, name, arguments):
        if name not in self.tools:
            raise ToolError("Tool unavailable. Use list to inspect the available tools.")
        schema = self.tools[name].inputSchema
        if not Draft202012Validator(schema).is_valid(arguments):
            raise ToolError("Invalid arguments. Check the required fields and types with list.")
        if name == "search_reports":
            try:
                screen(arguments["query"], limit=500)
            except ValueError:
                raise ToolError("Unsafe search query.") from None
        try:
            async with asyncio.timeout(TIMEOUT):
                reply = await self.session.call_tool(name, arguments, read_timeout_seconds=timedelta(seconds=TIMEOUT))
        except Exception:
            raise ToolError("MCP request failed or timed out.") from None
        if reply.isError:
            if name == "search_reports" and getattr(next(iter(reply.content), None), "text", None) == BLOCKED:
                raise ToolError(BLOCKED)
            if name == "calculate_ratio":
                raise ToolError("Calculation rejected. Use decimal strings and a nonzero denominator.")
            raise ToolError("Search rejected. Check the query, report content and local index.")
        # Never treat an error message or arbitrary text as financial evidence.
        try:
            model = SearchResult if name == "search_reports" else RatioResult
            result = model.model_validate(bounded(reply.structuredContent))
            if isinstance(result, SearchResult):
                if len(result.hits) > self.top_k or len({h.chunk_id for h in result.hits}) != len(result.hits):
                    raise ValueError
                check_hits(result.hits)
                for hit in result.hits:
                    screen(hit.chunk_id, limit=1024)
                    if any(c in hit.source for c in ("/", "\\", "[", "]")):
                        raise ValueError
            else:
                screen(result.formula, limit=500)
            return result.model_dump()
        except (ValidationError, ValueError):
            raise ToolError("Invalid or unsafe MCP result.") from None


@asynccontextmanager
async def connect(directory=None, top_k=5, mode="bm25"):
    """Launch the matching Python environment and reuse one session for all calls."""
    args = ["-I", "-m", "financial_research_ai.agentic.mcp_server", "--top-k", str(top_k)]
    if directory is not None:
        args.extend(["--directory", str(directory)])
    if mode not in ("bm25", "hybrid"):
        raise ToolError("Choose bm25 or hybrid.")
    args.extend(["--mode", mode])
    # STDIO inherits a restricted environment. Never place credentials in command arguments.
    env = {}
    if mode == "hybrid":
        key = os.getenv("MCP_EMBEDDING_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise ToolError("Set OPENAI_API_KEY for hybrid search or use bm25.")
        env["OPENAI_API_KEY"] = key
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        async with asyncio.timeout(TIMEOUT):
            info = await session.initialize()
            if info.serverInfo.name != "financial-document-analysis":
                raise ToolError("Unexpected MCP server.")
            # This server publishes both financial tools in one response.
            discovery = await session.list_tools()
            if discovery.nextCursor is not None:
                raise ToolError("Unexpected additional tool definitions.")
        yield FinancialClient(session, discovery.tools, mode, top_k)


def display(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def show_tools(client):
    display([tool.model_dump(include={"name", "description", "inputSchema"})
             for tool in client.tools.values()])


async def interactive(client):
    print("Available:", ", ".join(client.tools), "| list | quit")
    while True:
        name = input("Tool> ").strip()
        if name in ("quit", "exit"):
            return
        if name == "list":
            show_tools(client)
        elif name in client.tools:
            fields = client.tools[name].inputSchema["required"]
            arguments = {field: input(f"{field}> ").strip() for field in fields}
            try:
                display(await client.call(name, arguments))
            except ToolError as exc:
                print(exc, file=sys.stderr)
        else:
            print("Unknown tool. Enter list or quit.")


async def run(args):
    async with connect(args.directory, args.top_k, args.mode) as client:
        try:
            if args.command == "list":
                show_tools(client)
            elif args.command == "interactive":
                await interactive(client)
            else:
                fields = ("query",) if args.command == "search_reports" else ("numerator", "denominator")
                display(await client.call(args.command, {k: getattr(args, k) for k in fields}))
        except ToolError as exc:
            print(exc, file=sys.stderr)
            return 1
        except EOFError:
            return 0
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bm25", "hybrid"), default="bm25",
                        help="Hybrid embeds queries using OpenAI. Default: local BM25.")
    parser.add_argument("--directory", type=Path, help="Existing Chroma directory for the server")
    parser.add_argument("--top-k", type=int, default=5, help="Search result limit (1-20)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Inspect discovered tool schemas")
    commands.add_parser("interactive", help="Call multiple tools in one session")
    search = commands.add_parser("search_reports", help="Search indexed reports")
    search.add_argument("query")
    ratio = commands.add_parser("calculate_ratio", help="Divide two decimal amounts")
    ratio.add_argument("numerator")
    ratio.add_argument("denominator")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        parser.error("Use --top-k between 1 and 20.")
    try:
        return asyncio.run(run(args))
    except ToolError as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"MCP session failed ({type(exc).__name__}). Check the server and environment.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
