"""Expose existing report retrieval as a LangChain tool."""

import json
import re
from decimal import Decimal, localcontext
from pathlib import Path

from chromadb.errors import ChromaError
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langsmith import tracing_context
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .guardrails import check_hits, check_question, screen
from ..ask import FORMAT, INSTRUCTIONS
from ..langchain_rag.ask import generation_cost, render_response, retrieval_chain
from ..langchain_rag.models import chat_model, embedding_model
from ..langchain_rag.retriever import existing_store
from ..langchain_rag.vectorstore import DIRECTORY


class RatioInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    numerator: str = Field(pattern=r"^-?[0-9]{1,24}(\.[0-9]{1,12})?$",
                           description="Dividend copied from the question or selected report evidence as a signed decimal string.")
    denominator: str = Field(pattern=r"^-?[0-9]{1,24}(\.[0-9]{1,12})?$",
                             description="Nonzero divisor in the same units as the dividend.")


@tool(args_schema=RatioInput)
def calculate_ratio(numerator: str, denominator: str):
    """Divide two supplied amounts. Return both a multiple and percentage, e.g. income over revenue."""
    top, bottom = Decimal(numerator), Decimal(denominator)
    if not bottom:
        raise ValueError("Cannot calculate a ratio with a zero denominator.")
    with localcontext() as context:
        context.prec = 40
        ratio = top / bottom
        return f"{top} / {bottom} = {ratio:.8g}x ({ratio * 100:.2f}%)"


# Use the same number boundaries for context selection and source validation.
AMOUNT = re.compile(r"(?<![\w.,+-])[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
                    r"(?:\.[0-9]+)?(?!\w|[.,][0-9])")


def decimal_amounts(question):
    return [Decimal(n.replace(",", "")) for n in AMOUNT.findall(question)]


def validate_operands(args, question):
    amounts = decimal_amounts(question)
    for key in ("numerator", "denominator"):
        value = Decimal(args[key])
        if value not in amounts:
            raise ValueError("Supply both ratio amounts explicitly in the same units.")
        amounts.remove(value)


class UnsafePassage(ValueError):
    """Distinguish safety rejections from an unavailable index."""


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=500, strict=True,
                       description="Company, fiscal period and financial metric to look up.")


def build_search_tool(retrieve):
    """Bind a configured retrieval chain without exposing its settings as arguments."""

    @tool(args_schema=SearchInput, response_format="content_and_artifact")
    def search_reports(query: str):
        """Find passages in indexed financial reports and return their text, filenames and PDF pages."""
        if retrieve is None:
            raise ValueError("Search execution is disabled for this tool definition.")
        screen(query, limit=500)
        result = retrieve.invoke(query)
        try:
            check_hits(result["hits"])
        except ValueError as exc:
            raise UnsafePassage(str(exc)) from None
        passages = [{"id": i, "source": hit.source, "page": hit.page, "text": hit.text}
                    for i, hit in enumerate(result["hits"], 1)]
        # The model can receive the JSON. Python keeps the original hits for citations.
        return json.dumps(passages, ensure_ascii=False), result

    return search_reports


def local_search_tool(directory, k, mode="bm25"):
    if mode not in ("bm25", "hybrid"):
        raise ValueError("Choose bm25 or hybrid.")
    embeddings = embedding_model() if mode == "hybrid" else None
    store, count = existing_store(directory or DIRECTORY, embeddings)
    retrieve = retrieval_chain(store, embeddings, min(k, count), mode, allow_empty=True)
    return build_search_tool(retrieve)


def run_tool(query: str | None, directory: Path | None, k: int):
    with tracing_context(enabled=False):
        if query is None:
            # Inspecting a schema requires neither an index nor a model.
            definition = convert_to_openai_tool(build_search_tool(None))
            print(json.dumps(definition, indent=2))
            return
        if k < 1:
            raise ValueError("Use a positive --top-k.")
        if not 1 <= len(query.strip()) <= 500:
            raise ValueError("Enter a query of 1 to 500 characters.")
        try:
            search_reports = local_search_tool(directory, k)
            content = search_reports.invoke({"query": query})
        except ChromaError as exc:
            raise ValueError(f"Chroma search failed ({type(exc).__name__}). Check --directory.") from None
        print(json.dumps(json.loads(content), indent=2, ensure_ascii=False))


def bind_report_tool(chat, *, allow_ratio=False):
    """Configure the chat model locally. No retrieval backend is needed for planning."""
    search_reports = build_search_tool(None)
    tools = [search_reports, calculate_ratio] if allow_ratio else [search_reports]
    return chat.bind_tools(tools, tool_choice="auto", parallel_tool_calls=False)


def request_plan(bound_chat, question, *, allow_ratio=False):
    """One model call. Return the AIMessage so its usage and call ID are preserved."""
    check_question(question)
    ratio_rule = (
        "Use calculate_ratio for a single division or margin when both amounts are explicitly "
        "given in the same units. Copy numbers as decimal strings without thousands separators. "
        "For operating margin divide operating income by revenue. Never use dates as amounts. "
        "If amounts need report verification, use search_reports instead. "
        "For report operating margin search for both operating income and sales revenues "
        "in the requested fiscal year and scope. "
        "For unclear operands, different units or a zero divisor, request no tool. "
        if allow_ratio else ""
    )
    return bound_chat.invoke([
        ("system", ratio_rule + "Use search_reports for questions requiring financial report evidence. "
         "Keep the company, fiscal period and requested metric in the query. "
         "If the request is unrelated or needs clarification, make no call. "
         "Do not answer the question or invent figures."),
        ("human", question.strip()),
    ])


def proposed_call(message, *, allow_ratio=False, allow_human=False):
    """Validate the proposal without running it."""
    if message.response_metadata.get("status", "completed") != "completed":
        raise ValueError("Incomplete model response. No tool executed.")
    if message.invalid_tool_calls or len(message.tool_calls) > 1:
        raise ValueError("Expected at most one valid tool request. No tool executed.")
    if not message.tool_calls:
        return None
    call = message.tool_calls[0]
    schemas = {"search_reports": SearchInput}
    if allow_ratio:
        schemas["calculate_ratio"] = RatioInput
    if allow_human:
        from .review import Clarification
        schemas["ask_human"] = Clarification
    if call["name"] not in schemas or not call.get("id"):
        raise ValueError("Unexpected tool name or missing call ID. No tool executed.")
    try:
        arguments = schemas[call["name"]].model_validate(call["args"])
    except ValidationError:
        if call["name"] == "ask_human":
            raise ValueError("Invalid clarification request.") from None
        if call["name"] == "calculate_ratio":
            raise ValueError("Invalid ratio arguments.") from None
        raise ValueError("Invalid search arguments. No tool executed.") from None
    screen(call["id"], limit=256)
    for value in arguments.model_dump().values():
        screen(value, limit=500)
    return {"name": call["name"], "args": arguments.model_dump(), "id": call["id"]}


def show_plan(question):
    try:
        with tracing_context(enabled=False):
            bound = bind_report_tool(chat_model())
            message = request_plan(bound, question)
    except APIError as exc:
        raise ValueError(f"OpenAI request failed ({type(exc).__name__}, HTTP "
                         f"{getattr(exc, 'status_code', 'unavailable')}).") from None
    usage = message.usage_metadata
    if usage:
        print(f"{usage['input_tokens']} input tokens, {usage['output_tokens']} output tokens")
    cost = generation_cost(message)
    print(f"Estimated cost: ${cost:.8f} USD" if cost is not None else "Estimated cost unavailable.")
    call = proposed_call(message)
    if call is None:
        print("GPT requested no tool. No tool executed.")
    else:
        print("Proposed tool call (not executed)")
        print(json.dumps(call, indent=2, ensure_ascii=False))


def execute_search(plan, directory, k):
    """Dispatch only a validated search_reports call. No model-controlled paths."""
    call = proposed_call(plan)
    if call is None:
        return None
    search_reports = local_search_tool(directory, k)
    # A ToolCall envelope makes LangChain produce a ToolMessage with the same ID.
    result = search_reports.invoke({**call, "type": "tool_call"})
    if (not isinstance(result, ToolMessage) or result.tool_call_id != call["id"]
            or result.status != "success"):
        raise ValueError("Unexpected search response. Answer withheld.")
    return result


def execute_turn(chat, question, directory=None, k=5, trace=False):
    """Run a single search round and return the answer and billable model messages."""
    if not 1 <= k <= 20:
        raise ValueError("Use --top-k between 1 and 20 for automatic searches.")
    plan = request_plan(bind_report_tool(chat), question)
    result = execute_search(plan, directory, k)
    if result is None:
        return "No search requested. Specify the company, financial metric and period.", [plan]

    hits = result.artifact["hits"]
    if trace:
        call = plan.tool_calls[0]
        print(f"AIMessage | {call['name']} | id={call['id']}")
        print(f"  Arguments: {json.dumps(call['args'])}")
        print(f"ToolMessage | tool_call_id={result.tool_call_id} | {len(hits)} passages")
        for i, hit in enumerate(hits, 1):
            print(f"  {i}. {hit.source} | PDF page {hit.page}")
    if not hits:
        return "No matching passages. Answer generation skipped.", [plan]

    # Replay the request and its matching result. The answer model has no tools.
    response = chat.bind(text={"format": FORMAT}).invoke([
        ("system", INSTRUCTIONS),
        ("human", question.strip()),
        plan,
        result,
    ])
    answer = render_response({"response": response, "hits": hits})
    screen(answer)
    return answer, [plan, response]


def show_execution(question, directory, k, trace=False):
    try:
        with tracing_context(enabled=False):
            answer, messages = execute_turn(chat_model(), question, directory, k, trace)
    except APIError as exc:
        raise ValueError(f"OpenAI request failed ({type(exc).__name__}, HTTP "
                         f"{getattr(exc, 'status_code', 'unavailable')}).") from None
    except ChromaError as exc:
        raise ValueError(f"Chroma search failed ({type(exc).__name__}). Check --directory.") from None
    for label, message in zip(("Planning", "Generation"), messages):
        usage = message.usage_metadata
        if usage:
            print(f"{label}: {usage['input_tokens']} input, {usage['output_tokens']} output tokens")
    fees = [generation_cost(message) for message in messages]
    print("Estimated total unavailable." if None in fees else f"Estimated total: ${sum(fees):.8f} USD")
    print(answer)
