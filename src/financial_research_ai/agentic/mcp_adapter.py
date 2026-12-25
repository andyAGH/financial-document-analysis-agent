"""Keep a single async MCP session available to the synchronous LangGraph loop."""

from contextlib import ExitStack, closing, contextmanager

from anyio.from_thread import start_blocking_portal
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool

from ..search import Hit
from .mcp_client import ToolError, connect
from .tools import RatioInput, SearchInput, build_search_tool, calculate_ratio


def financial_tools(client, portal):
    # Only accept the two contracts understood by the agent's argument validators.
    for name, schema in (("search_reports", SearchInput), ("calculate_ratio", RatioInput)):
        definition = client.tools.get(name)
        if definition is None or definition.inputSchema != schema.model_json_schema():
            raise ValueError(f"Missing or incompatible MCP tool: {name}.")

    def call(name, arguments):
        try:
            return portal.call(client.call, name, arguments)
        except ToolError as exc:
            raise ValueError(str(exc)) from None
        except Exception:
            raise ValueError("MCP tool call failed. Check the local server.") from None

    def retrieve(query):
        result = call("search_reports", {"query": query})
        # Restore the same artifact that observe uses to assign stable citation IDs.
        hits = [Hit(**item) for item in result["hits"]]
        return {"question": query, "hits": hits}

    def ratio(numerator: str, denominator: str):
        return call("calculate_ratio", {"numerator": numerator, "denominator": denominator})["formula"]

    search = build_search_tool(RunnableLambda(retrieve))
    calculator = StructuredTool.from_function(
        ratio, name="calculate_ratio", args_schema=RatioInput,
        description=calculate_ratio.description,
    )
    return [search, calculator]


@contextmanager
def mcp_tools(directory, top_k, mode="bm25"):
    # Close the async session normally even when the graph raises a validation error.
    # Otherwise the SDK's task group can wrap the agent error in an ExceptionGroup.
    with closing(ExitStack()) as stack:
        try:
            portal = stack.enter_context(start_blocking_portal())
            session = portal.wrap_async_context_manager(connect(directory, top_k, mode))
            client = stack.enter_context(session)
        except Exception:
            raise ValueError("Cannot start the local MCP server. Check the LangChain environment.") from None
        yield financial_tools(client, portal)
