"""Build a smaller model request without editing the graph's evidence."""

import json
from decimal import Decimal

from langchain_core.messages import ToolMessage

from ..langchain_rag.splitter import token_count
from ..ranking import terms
from .tools import AMOUNT

RADIUS = 110


def excerpt(text, operands, keywords):
    """Keep the entire table context when a passage contains a calculator input."""
    if any(Decimal(m.group().replace(",", "")) in operands for m in AMOUNT.finditer(text)):
        return text, True

    # Score overlapping windows using distinct question terms, without another API call.
    starts = range(0, len(text), RADIUS)
    best = max(starts, key=lambda i: len(keywords.intersection(terms(text[i:i+2*RADIUS]))), default=0)
    end = best + 2 * RADIUS
    prefix = "... " if best else ""
    suffix = " ..." if end < len(text) else ""
    return prefix + text[best:end] + suffix, False


def model_history(state, full_context=False):
    """Return request-only message copies plus estimated search payload tokens."""
    history = state.get("messages", [])
    keywords = set(terms(state["question"]))
    operands = {Decimal(v) for args, _ in state.get("calculations", []) for v in args.values()}
    request = []
    original = sent = 0
    seen = set()
    # Walk backwards so the newest copy of a repeated passage takes priority.
    for offset, msg in enumerate(reversed(history)):
        if isinstance(msg, ToolMessage) and msg.name == "search_reports":
            size = token_count(msg.content)
            original += size
            passages = json.loads(msg.content)
            if not full_context and offset:
                compact = []
                for rank, passage in enumerate(passages):
                    if passage["id"] in seen:
                        continue
                    snippet, matched = excerpt(passage["text"], operands, keywords)
                    if matched or rank < 2:
                        compact.append({**passage, "text": snippet})
                content = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
                if token_count(content) < size:
                    msg = msg.model_copy(update={"content": content, "artifact": None})
            seen.update(p["id"] for p in json.loads(msg.content))
            sent += token_count(msg.content)
        request.append(msg)
    return list(reversed(request)), {"original": original, "sent": sent}
