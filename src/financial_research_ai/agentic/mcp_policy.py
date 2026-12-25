"""Trusted definitions and result limits shared by the two local MCP processes."""

import json

from mcp import types

from .tools import RatioInput, SearchInput, build_search_tool, calculate_ratio

MAX_RESULT_BYTES = 256 * 1024
BLOCKED = "Report passage blocked by safety checks."


def definitions(mode):
    return [
        types.Tool(name="search_reports", description=build_search_tool(None).description + f" Mode: {mode}.",
                   inputSchema=SearchInput.model_json_schema()),
        types.Tool(name="calculate_ratio", description=calculate_ratio.description,
                   inputSchema=RatioInput.model_json_schema()),
    ]


def bounded(payload):
    # Limit the structured payload before server serialization and after client decoding.
    if len(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf8")) > MAX_RESULT_BYTES:
        raise ValueError("MCP result exceeds the size limit.")
    return payload
